import numpy as np
from scipy.optimize import minimize
import time

# ============================================================
# PHYSICAL CONSTANTS
# ============================================================
e = 1.602176634e-19
m_p = 1.67262192369e-27
m_n = 1.67492749804e-27
c = 299792458.0
h = 6.62607015e-34
mu0 = 4e-7 * np.pi

I_p = e * (m_p * c**2 / h)
I_n = e * (m_n * c**2 / h) * 0.676  # neutron coherence inside alpha

# ============================================================
# NEUMANN INTEGRATOR (same as before)
# ============================================================
def fast_neumann_energy(pos1, tilt1, yaw1, I1, pos2, tilt2, yaw2, I2,
                        radius=0.841e-15, steps=16):
    angles = np.linspace(0, 2*np.pi, steps, endpoint=False)

    def make_rot(tilt, yaw):
        return np.array([
            [np.cos(yaw), -np.sin(yaw)*np.cos(tilt),  np.sin(yaw)*np.sin(tilt)],
            [np.sin(yaw),  np.cos(yaw)*np.cos(tilt), -np.cos(yaw)*np.sin(tilt)],
            [0,            np.sin(tilt),               np.cos(tilt)]
        ])

    R1, R2 = make_rot(tilt1, yaw1), make_rot(tilt2, yaw2)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    r_local = np.vstack([radius * cos_a, radius * sin_a, np.zeros_like(angles)])
    dl_local = np.vstack([-radius * sin_a, radius * cos_a, np.zeros_like(angles)]) * (2 * np.pi / steps)

    r1_g = pos1[:, None] + R1 @ r_local
    dl1_g = R1 @ dl_local
    r2_g = pos2[:, None] + R2 @ r_local
    dl2_g = R2 @ dl_local

    total_sum = 0.0
    for i in range(steps):
        dr = r1_g[:, i:i+1] - r2_g
        dist = np.sqrt(np.sum(dr**2, axis=0))
        dist_safe = np.where(dist < 1e-18, 1e-18, dist)
        dots = np.sum(dl1_g[:, i:i+1] * dl2_g, axis=0)
        total_sum += np.sum(dots / dist_safe)

    return (mu0 * I1 * I2 / (4 * np.pi)) * total_sum / 1.602176634e-13  # MeV

# ============================================================
# N‑14 ENERGY FUNCTION (3α + Deuteron)
# Total variables: 24 (alphas) + 4 (deuteron) = 28
# ============================================================
def calculate_nitrogen14_energy(params, R_aa=2.7e-15, edge_length=1.0e-15,
                                deut_height=1.5e-15, deut_offset=0.5e-15, steps=16):
    # 3 Alpha centres (equilateral triangle)
    alpha_centers = [
        np.array([0, R_aa/np.sqrt(3), 0]),
        np.array([-R_aa/2, -R_aa/(2*np.sqrt(3)), 0]),
        np.array([R_aa/2, -R_aa/(2*np.sqrt(3)), 0])
    ]

    # Alpha internal tetrahedron vertices
    R_t = np.sqrt(3/8) * edge_length
    local_vertices = [
        np.array([0, 0, R_t]),
        np.array([R_t, 0, -R_t/3]),
        np.array([-R_t/2, R_t*np.sqrt(3)/2, -R_t/3]),
        np.array([-R_t/2, -R_t*np.sqrt(3)/2, -R_t/3])
    ]
    alpha_currents = [I_p, I_p, I_n, I_n]

    # Unpack parameters: 24 alpha angles + 4 deuteron angles
    alpha_angles = params[:24].reshape((3, 4, 2))
    # Deuteron: proton loop (tilt1, yaw1) and neutron loop (tilt2, yaw2)
    dp_tilt, dp_yaw = params[24], params[25]
    dn_tilt, dn_yaw = params[26], params[27]

    # Deuteron centre (above triangle centre)
    deut_center = np.array([0, 0, deut_height])

    # Deuteron proton and neutron positions – coaxial, offset along z
    proton_pos = deut_center + np.array([0, 0,  deut_offset/2])
    neut_pos   = deut_center + np.array([0, 0, -deut_offset/2])

    total_U = 0.0

    # 1. Alpha–Alpha interactions
    for a1 in range(3):
        for a2 in range(a1+1, 3):
            for l1 in range(4):
                pos1 = alpha_centers[a1] + local_vertices[l1]
                t1, y1 = alpha_angles[a1, l1, 0], alpha_angles[a1, l1, 1]
                for l2 in range(4):
                    pos2 = alpha_centers[a2] + local_vertices[l2]
                    t2, y2 = alpha_angles[a2, l2, 0], alpha_angles[a2, l2, 1]
                    total_U += fast_neumann_energy(pos1, t1, y1, alpha_currents[l1],
                                                   pos2, t2, y2, alpha_currents[l2],
                                                   steps=steps)

    # 2. Deuteron–Alpha interactions (proton and neutron loops)
    for a1 in range(3):
        for l1 in range(4):
            pos_a = alpha_centers[a1] + local_vertices[l1]
            t_a, y_a = alpha_angles[a1, l1, 0], alpha_angles[a1, l1, 1]
            # Proton loop of deuteron
            total_U += fast_neumann_energy(pos_a, t_a, y_a, alpha_currents[l1],
                                           proton_pos, dp_tilt, dp_yaw, I_p, steps=steps)
            # Neutron loop of deuteron
            total_U += fast_neumann_energy(pos_a, t_a, y_a, alpha_currents[l1],
                                           neut_pos, dn_tilt, dn_yaw, I_n, steps=steps)

    # 3. Deuteron internal interaction (proton–neutron)
    total_U += fast_neumann_energy(proton_pos, dp_tilt, dp_yaw, I_p,
                                   neut_pos,   dn_tilt, dn_yaw, I_n, steps=steps)

    return -total_U   # minimise negative energy

# ============================================================
# RUN OPTIMISATION
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("RealQM N‑14 (3α + Deuteron) Pure Electromagnetic Engine")
    print("=" * 60)

    # Seed: use same alpha yaw angles as C‑12, deuteron loops vertical
    best_angles = [0.7854, -0.7854, 0.3927]
    initial_guess = []
    for alpha_idx in range(3):
        for _ in range(4):
            initial_guess.extend([0.0, best_angles[alpha_idx]])
    # Deuteron: both loops start vertical (tilt=0, yaw=0)
    initial_guess.extend([0.0, 0.0, 0.0, 0.0])
    initial_guess = np.array(initial_guess)

    start_time = time.time()
    res = minimize(calculate_nitrogen14_energy, initial_guess,
                   method='L-BFGS-B',
                   args=(2.7e-15, 1.0e-15, 1.5e-15, 0.5e-15, 16),
                   options={'maxiter': 120, 'disp': True})

    final_mag = -res.fun
    predicted_binding_78 = final_mag * 7.8
    predicted_binding_90 = final_mag * 9.0

    print("\n--- Execution Finished ---")
    print(f"Maximised Magnetic Energy: {final_mag:.4f} MeV")
    print(f"Predicted Binding (×7.8): {predicted_binding_78:.2f} MeV")
    print(f"Predicted Binding (×9.0): {predicted_binding_90:.2f} MeV")
    print(f"Experimental N‑14 binding: 104.66 MeV")
    print(f"Execution time: {time.time() - start_time:.2f} s")

    input("\nPress ENTER to close...")