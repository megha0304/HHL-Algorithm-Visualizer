"""
HHL Algorithm + Amplitude Amplification
Recreates Harrow-Hassidim-Lloyd (2009) arXiv:0811.3171

Includes:
  1. Classical solve A x = b and <x|M|x>
  2. HHL circuit (phase estimation + controlled rotation + post-selection)
  3. Amplitude amplification (Appendix A1)
  4. Condition number dependence plots
  5. Complexity scaling comparison
  6. SWAP test for comparing stable states

Requirements:
  pip install qiskit qiskit-aer numpy scipy matplotlib
"""

import numpy as np
from scipy.linalg import expm, norm
import matplotlib.pyplot as plt

# =============================================================================
# Qiskit imports (version-safe)
# =============================================================================
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile

try:
    from qiskit.circuit.library import PhaseEstimation, StatePreparation
except ImportError:
    from qiskit.circuit.library import QFTPhaseEstimation as PhaseEstimation
    from qiskit.circuit.library import Initialize as StatePreparation

try:
    from qiskit_aer import AerSimulator
except ImportError:
    from qiskit import Aer
    def AerSimulator(**kwargs):
        return Aer.get_backend("aer_simulator")


# =============================================================================
# Classical utilities
# =============================================================================

def classical_solve(A, b):
    """Exact classical solution x = A^{-1} b."""
    return np.linalg.solve(A, b)


def classical_expectation(A, b, M):
    """Compute x^T M x classically."""
    x = classical_solve(A, b)
    x = x / norm(x)
    return np.real(x.conj() @ M @ x)


def condition_number(A):
    """kappa = sigma_max / sigma_min for Hermitian A."""
    eigs = np.linalg.eigvalsh(A)
    return eigs[-1] / max(eigs[0], 1e-12)


# =============================================================================
# Hamiltonian simulation: U = e^{i A t}
# Uses qc.unitary() — no UnitaryGate import needed
# =============================================================================

def make_e_iAt_gate(A, t, label="e_iAt"):
    """Build exp(i A t) as a Gate using qc.unitary()."""
    U = expm(1j * A * t)
    n = int(np.ceil(np.log2(A.shape[0])))
    qc = QuantumCircuit(n, name=label)
    qc.unitary(U, range(n))
    return qc.to_gate(label=label)


# =============================================================================
# State preparation B: |0...0> -> |b>
# =============================================================================

def b_preparation_gate(b, n_b):
    """Prepare |b> from all-zero state."""
    b = np.asarray(b, dtype=complex)
    b = b / norm(b)
    padded = np.zeros(2 ** n_b, dtype=complex)
    padded[: len(b)] = b
    sp = StatePreparation(padded)
    sp.label = "B"
    return sp


# =============================================================================
# Reflection operators (paper Appendix A1)
#   R_succ = I - 2|well><well|   (ancilla |1> = success)
#   R_init = I - 2|0...0><0...0|
# =============================================================================

def reflection_about_zero(num_qubits, label="R_init"):
    """R_init = I - 2|0...0><0...0|"""
    qc = QuantumCircuit(num_qubits, name=label)
    qc.x(range(num_qubits))
    qc.h(num_qubits - 1)
    if num_qubits == 1:
        qc.z(0)
    else:
        qc.mcx(list(range(num_qubits - 1)), num_qubits - 1)
    qc.h(num_qubits - 1)
    qc.x(range(num_qubits))
    return qc.to_gate(label=label)


def reflection_about_ancilla_one(anc_idx, num_qubits, label="R_succ"):
    """R_succ = I - 2|1><1| on ancilla qubit (= Z gate)."""
    qc = QuantumCircuit(num_qubits, name=label)
    qc.z(anc_idx)
    return qc.to_gate(label=label)


# =============================================================================
# Controlled RY for eigenvalue inversion rotation
# =============================================================================

def _controlled_ry(n_ctrl, ctrl_state, theta):
    """Multi-controlled RY on ancilla when PE register equals ctrl_state."""
    from qiskit.circuit.library import RYGate

    qc = QuantumCircuit(n_ctrl + 1)
    for i, bit in enumerate(reversed(ctrl_state)):
        if bit == "0":
            qc.x(i)
    qc.append(RYGate(theta).control(n_ctrl), list(range(n_ctrl + 1)))
    for i, bit in enumerate(reversed(ctrl_state)):
        if bit == "0":
            qc.x(i)
    return qc.to_gate(label=f"CRY_{ctrl_state}")


# =============================================================================
# Build U_invert (HHL without measurement)
# =============================================================================

def build_u_invert(A, n_pe_qubits, t0, kappa, use_filter=True):
    """
    U_invert = QPE + controlled rotation + inverse QPE

    Registers:
      b_reg : log2(N) qubits
      pe_reg: n_pe_qubits
      anc   : 1 qubit (post-selection flag)
    """
    N = A.shape[0]
    n_b = int(np.ceil(np.log2(N)))
    total = n_b + n_pe_qubits + 1

    b_idx = list(range(n_b))
    pe_idx = list(range(n_b, n_b + n_pe_qubits))
    anc_idx = n_b + n_pe_qubits

    qc = QuantumCircuit(total, name="U_invert")

    # Phase estimation with U = e^{i A t_step}
    t_step = t0 / (2 ** n_pe_qubits)
    u_gate = make_e_iAt_gate(A, t_step)
    pe = PhaseEstimation(n_pe_qubits, u_gate).to_gate()
    qc.append(pe, pe_idx + b_idx)

    # Controlled rotation: |lambda> -> sqrt(1-C^2/lambda^2)|0> + (C/lambda)|1>
    C = 0.5 / kappa
    for k in range(2 ** n_pe_qubits):
        lam_k = max(2 * np.pi * k / t0, 2 * np.pi / t0)

        if use_filter:
            # Filter functions f(lambda) from paper Appendix A3a
            if lam_k >= 1 / kappa:
                f_lam = 1 / (2 * kappa * lam_k)
            elif lam_k >= 1 / (2 * kappa):
                alpha = (lam_k - 1 / (2 * kappa)) / (1 / kappa - 1 / (2 * kappa))
                f_lam = 0.5 * np.sin(np.pi / 2 * alpha) / (kappa * lam_k)
            else:
                f_lam = 0.0
            ratio = min(abs(f_lam), 1.0)
        else:
            ratio = min(abs(C / lam_k), 1.0)

        if ratio < 1e-12:
            continue

        theta = 2 * np.arcsin(ratio)
        ctrl_state = format(k, f"0{n_pe_qubits}b")
        cry = _controlled_ry(n_pe_qubits, ctrl_state, theta)
        qc.append(cry, pe_idx + [anc_idx])

    # Uncompute phase estimation
    qc.append(pe.inverse(), pe_idx + b_idx)

    meta = {
        "n_b": n_b,
        "n_pe_qubits": n_pe_qubits,
        "anc_idx": anc_idx,
        "n_total": total,
        "kappa": kappa,
        "t0": t0,
    }
    return qc.to_gate(label="U_invert"), meta


# =============================================================================
# HHL circuits: with and without amplitude amplification
# =============================================================================

def build_hhl_no_aa(A, b, n_pe_qubits=5):
    """Plain HHL: B -> U_invert -> measure ancilla."""
    kappa = condition_number(A)
    t0 = 2 * np.pi * kappa
    u_invert, meta = build_u_invert(A, n_pe_qubits, t0, kappa)

    n_b = meta["n_b"]
    anc_idx = meta["anc_idx"]
    n_total = meta["n_total"]
    b_reg = list(range(n_b))

    qr = QuantumRegister(n_total, "q")
    cr = ClassicalRegister(1, "c_anc")
    qc = QuantumCircuit(qr, cr)

    b_gate = b_preparation_gate(b, n_b)
    qc.append(b_gate, b_reg)
    qc.append(u_invert, range(n_total))
    qc.measure(anc_idx, cr)

    return qc, meta


def build_hhl_with_aa(A, b, n_pe_qubits=5, aa_iterations=None):
    """
    HHL + amplitude amplification (paper Appendix A1):

      Start: U_invert B |initial>
      Repeat m times:
        U_invert · B · R_init · B† · U_invert† · R_succ
    """
    kappa = condition_number(A)
    t0 = 2 * np.pi * kappa
    u_invert, meta = build_u_invert(A, n_pe_qubits, t0, kappa)

    n_b = meta["n_b"]
    anc_idx = meta["anc_idx"]
    n_total = meta["n_total"]
    b_reg = list(range(n_b))

    if aa_iterations is None:
        aa_iterations = max(1, int(np.ceil(kappa / 2)))

    meta["aa_iterations"] = aa_iterations

    qr = QuantumRegister(n_total, "q")
    cr = ClassicalRegister(1, "c_anc")
    qc = QuantumCircuit(qr, cr)

    b_gate = b_preparation_gate(b, n_b)
    r_succ = reflection_about_ancilla_one(anc_idx, n_total)
    r_init = reflection_about_zero(n_total)

    # B |initial>
    qc.append(b_gate, b_reg)

    # Amplitude amplification iterations
    for _ in range(aa_iterations):
        qc.append(r_succ, range(n_total))
        qc.append(u_invert.inverse(), range(n_total))
        qc.append(b_gate.inverse(), b_reg)
        qc.append(r_init, range(n_total))
        qc.append(b_gate, b_reg)
        qc.append(u_invert, range(n_total))

    qc.measure(anc_idx, cr)
    return qc, meta


# =============================================================================
# Extract |x> from post-selected statevector
# =============================================================================

def extract_postselected_x(sv, meta, N):
    """
    Post-select on ancilla=|1> and PE register=|0>.
    Returns normalized |x> and success probability.
    """
    n_b = meta["n_b"]
    n_pe = meta["n_pe_qubits"]
    anc_idx = meta["anc_idx"]

    x = np.zeros(N, dtype=complex)
    prob = 0.0

    for idx in range(len(sv)):
        anc = (idx >> anc_idx) & 1
        if anc != 1:
            continue
        pe = (idx >> n_b) & ((1 << n_pe) - 1)
        if pe != 0:
            continue
        b_val = idx & ((1 << n_b) - 1)
        if b_val < N:
            x[b_val] += sv[idx]
            prob += abs(sv[idx]) ** 2

    if prob > 1e-12:
        x /= np.sqrt(prob)
    return x, prob


def ancilla_success_rate(counts):
    """Fraction of shots where ancilla = |1>."""
    total = sum(counts.values())
    success = sum(v for k, v in counts.items() if k.replace(" ", "").endswith("1"))
    return success / total if total > 0 else 0.0


# =============================================================================
# Run HHL and compare classical vs quantum
# =============================================================================

def run_hhl(A, b, M=None, n_pe_qubits=5, use_aa=False, aa_iterations=None, shots=8192):
    """Run HHL simulation and return results dict."""
    N = A.shape[0]

    if use_aa:
        qc_meas, meta = build_hhl_with_aa(A, b, n_pe_qubits, aa_iterations)
    else:
        qc_meas, meta = build_hhl_no_aa(A, b, n_pe_qubits)

    # Statevector for |x> extraction
    from qiskit.quantum_info import Statevector
    qc_sv = qc_meas.remove_final_measurements(inplace=False)
    sv = Statevector(qc_sv)
    x_quantum, post_prob = extract_postselected_x(sv, meta, N)

    # Shot-based success rate using Statevector sampling
    counts = sv.sample_counts(shots, qargs=[meta["anc_idx"]])
    counts = {str(k): int(v) for k, v in counts.items()}
    success_rate = ancilla_success_rate(counts)

    # Classical reference
    x_classical = classical_solve(A, b)
    x_classical_norm = x_classical / norm(x_classical)

    fidelity = abs(x_classical_norm.conj() @ x_quantum) ** 2 if post_prob > 1e-12 else 0.0

    result = {
        "kappa": meta["kappa"],
        "x_classical": x_classical,
        "x_quantum": x_quantum,
        "fidelity": fidelity,
        "post_selection_prob": post_prob,
        "ancilla_success_rate": success_rate,
        "use_aa": use_aa,
        "aa_iterations": meta.get("aa_iterations", 0),
    }

    if M is not None:
        result["expectation_classical"] = classical_expectation(A, b, M)
        x_q_norm = x_quantum / max(norm(x_quantum), 1e-12)
        result["expectation_quantum"] = np.real(x_q_norm.conj() @ M @ x_q_norm)

    return result


def compare_with_without_aa(A, b, n_pe_qubits=5, shots=8192):
    """Side-by-side comparison: plain HHL vs HHL + amplitude amplification."""
    kappa = condition_number(A)
    print("=" * 65)
    print("HHL: Without vs With Amplitude Amplification")
    print("=" * 65)
    print(f"kappa (condition number) = {kappa:.3f}")
    print(f"Paper: success ~ O(1/kappa^2) without AA, boosted with AA\n")

    res_no_aa = run_hhl(A, b, n_pe_qubits=n_pe_qubits, use_aa=False, shots=shots)
    res_aa = run_hhl(A, b, n_pe_qubits=n_pe_qubits, use_aa=True, shots=shots)

    print(f"Without AA: success rate = {res_no_aa['ancilla_success_rate']:.4f}")
    print(f"With AA:    success rate = {res_aa['ancilla_success_rate']:.4f}")
    factor = res_aa["ancilla_success_rate"] / max(res_no_aa["ancilla_success_rate"], 1e-12)
    print(f"Amplification factor     = {factor:.2f}x")

    print(f"\nClassical x / ||x|| = {np.real(res_no_aa['x_classical'] / norm(res_no_aa['x_classical']))}")
    print(f"HHL x (no AA)       = {np.real(res_no_aa['x_quantum'])}  fidelity={res_no_aa['fidelity']:.4f}")
    print(f"HHL x (with AA)     = {np.real(res_aa['x_quantum'])}  fidelity={res_aa['fidelity']:.4f}")
    print()
    return res_no_aa, res_aa


# =============================================================================
# Geometric AA schedule (paper Appendix A1)
# Repeat with m = 1, 2, 4, 8, ... until m >= kappa
# =============================================================================

def run_geometric_aa(A, b, n_pe_qubits=5, shots=4096):
    kappa = condition_number(A)

    schedule = []
    m = 1
    while m <= max(1, int(np.ceil(kappa))):
        schedule.append(m)
        m *= 2
    if schedule[-1] < kappa:
        schedule.append(int(np.ceil(kappa)))

    print("=" * 65)
    print("Geometric Amplitude Amplification Schedule")
    print("=" * 65)
    print(f"Schedule: {schedule}\n")

    best = {"success_rate": 0.0}
    for m in schedule:
        qc, meta = build_hhl_with_aa(A, b, n_pe_qubits, aa_iterations=m)
        from qiskit.quantum_info import Statevector
        qc_sv = qc.remove_final_measurements(inplace=False)
        sv = Statevector(qc_sv)
        counts = sv.sample_counts(shots, qargs=[meta["anc_idx"]])
        counts = {str(k): int(v) for k, v in counts.items()}
        rate = ancilla_success_rate(counts)
        print(f"  m = {m:3d}  success rate = {rate:.4f}")
        if rate > best["success_rate"]:
            best = {"success_rate": rate, "aa_iterations": m}

    print(f"\nBest: m={best['aa_iterations']}, rate={best['success_rate']:.4f}\n")
    return best, schedule


# =============================================================================
# EXPERIMENT 1: Basic HHL
# =============================================================================

def experiment_basic():
    print("=" * 65)
    print("EXPERIMENT 1: Basic HHL — solve A x = b, estimate <x|M|x>")
    print("=" * 65)

    A = np.array([[1.0, 0.5],
                  [0.5, 1.0]])
    b = np.array([1.0, 0.2])
    M = np.array([[1.0, 0.0],
                  [0.0, 0.0]])

    res = run_hhl(A, b, M=M, n_pe_qubits=5, use_aa=False)

    print(f"kappa               = {res['kappa']:.3f}")
    print(f"Classical x         = {res['x_classical']}")
    print(f"Quantum x (HHL)     = {np.real(res['x_quantum'])}")
    print(f"State fidelity        = {res['fidelity']:.4f}")
    print(f"Post-selection prob   = {res['post_selection_prob']:.4f}")
    print(f"Ancilla success rate  = {res['ancilla_success_rate']:.4f}")
    print(f"<x|M|x> classical    = {res['expectation_classical']:.6f}")
    print(f"<x|M|x> quantum      = {res['expectation_quantum']:.6f}")
    print()


# =============================================================================
# EXPERIMENT 2: Condition number dependence
# =============================================================================

def experiment_condition_number():
    print("=" * 65)
    print("EXPERIMENT 2: Success probability vs kappa")
    print("=" * 65)

    kappas, rates_no_aa, rates_aa = [], [], []

    for scale in np.linspace(0.05, 0.45, 9):
        A = np.array([[1.0, scale], [scale, 1.0]])
        b = np.array([1.0, 0.0])
        kappa = condition_number(A)

        r0 = run_hhl(A, b, n_pe_qubits=5, use_aa=False, shots=4096)
        r1 = run_hhl(A, b, n_pe_qubits=5, use_aa=True, shots=4096)

        kappas.append(kappa)
        rates_no_aa.append(r0["ancilla_success_rate"])
        rates_aa.append(r1["ancilla_success_rate"])
        print(f"  kappa={kappa:6.2f}  no AA={r0['ancilla_success_rate']:.4f}  with AA={r1['ancilla_success_rate']:.4f}")

    plt.figure(figsize=(8, 4))
    plt.scatter(kappas, rates_no_aa, label="Without AA", zorder=3)
    plt.scatter(kappas, rates_aa, label="With AA", zorder=3)
    if kappas[0] > 0:
        scale_ref = rates_no_aa[0] * kappas[0] ** 2
        k_fine = np.linspace(min(kappas), max(kappas), 100)
        plt.plot(k_fine, scale_ref / k_fine ** 2, "r--", label=r"$\propto 1/\kappa^2$")
    plt.xlabel(r"Condition number $\kappa$")
    plt.ylabel("Ancilla |1> success probability")
    plt.title("HHL post-selection success vs kappa (Harrow et al. 2009)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("hhl_kappa_dependence.png", dpi=150)
    print("\nSaved: hhl_kappa_dependence.png\n")


# =============================================================================
# EXPERIMENT 3: Complexity scaling (theoretical)
# =============================================================================

def experiment_complexity_scaling():
    print("=" * 65)
    print("EXPERIMENT 3: Classical vs Quantum complexity (theoretical)")
    print("=" * 65)

    N_values = [2 ** k for k in range(4, 16)]
    kappa, s, eps = 10, 5, 0.01

    classical = [N * s * np.sqrt(kappa) * np.log(1 / eps) for N in N_values]
    quantum = [np.log2(N) * s ** 2 * kappa ** 2 / eps for N in N_values]

    plt.figure(figsize=(8, 4))
    plt.loglog(N_values, classical, "b-o", label=r"Classical $\tilde{O}(N\sqrt{\kappa})$")
    plt.loglog(N_values, quantum, "r-s", label=r"Quantum HHL $\tilde{O}(\log N \cdot \kappa^2 / \epsilon)$")
    plt.xlabel("System size N")
    plt.ylabel("Operation count (arb. units)")
    plt.title(f"Complexity comparison (kappa={kappa}, s={s}, eps={eps})")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig("hhl_complexity_scaling.png", dpi=150)
    print("Saved: hhl_complexity_scaling.png\n")


# =============================================================================
# EXPERIMENT 4: SWAP test (paper Section I)
# =============================================================================

def swap_test_fidelity(state_a, state_b, shots=4096):
    """SWAP test: P(0) = (1 + |<a|b>|^2) / 2"""
    n = int(np.ceil(np.log2(len(state_a))))
    qr = QuantumRegister(2 * n + 1, "q")
    cr = ClassicalRegister(1, "c")
    qc = QuantumCircuit(qr, cr)

    anc = 0
    reg_a = list(range(1, n + 1))
    reg_b = list(range(n + 1, 2 * n + 1))

    qc.h(anc)
    qc.append(StatePreparation(state_a / norm(state_a)), reg_a)
    qc.append(StatePreparation(state_b / norm(state_b)), reg_b)
    for i in range(n):
        qc.cswap(anc, reg_a[i], reg_b[i])
    qc.h(anc)
    qc.measure(anc, cr)

    from qiskit.quantum_info import Statevector
    qc_sv = qc.remove_final_measurements(inplace=False)
    sv = Statevector(qc_sv)
    counts = sv.sample_counts(shots, qargs=[anc])
    counts = {str(k): int(v) for k, v in counts.items()}
    p0 = counts.get("0", 0) / shots
    return 2 * p0 - 1


def experiment_swap_test():
    print("=" * 65)
    print("EXPERIMENT 4: SWAP test — compare stable states")
    print("=" * 65)

    A1 = np.array([[0.3, 0.1], [0.1, 0.3]])
    A2 = np.array([[0.3, 0.15], [0.15, 0.3]])
    b = np.array([1.0, 0.5])
    I = np.eye(2)

    x1 = np.linalg.solve(I - A1, b)
    x2 = np.linalg.solve(I - A2, b)

    overlap_sq = swap_test_fidelity(x1, x2)
    classical = abs(x1.conj() @ x2) ** 2 / (norm(x1) ** 2 * norm(x2) ** 2)

    print(f"Classical |<x|x'>|^2 = {classical:.4f}")
    print(f"SWAP test estimate    = {overlap_sq:.4f}")
    print()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  HHL Quantum Linear Systems Solver")
    print("  Harrow, Hassidim, Lloyd (2009) — arXiv:0811.3171")
    print("=" * 65 + "\n")

    # Run all experiments
    experiment_basic()

    A = np.array([[1.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, 0.2])
    compare_with_without_aa(A, b)
    run_geometric_aa(A, b)

    experiment_condition_number()
    experiment_complexity_scaling()
    experiment_swap_test()

    print("=" * 65)
    print("All experiments complete.")
    print("Plots saved: hhl_kappa_dependence.png, hhl_complexity_scaling.png")
    print("=" * 65)