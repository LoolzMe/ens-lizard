"""ARK4(3)6L[2]SA of Kennedy and Carpenter (2003). The numbers were typed from memory, so check() tests every order condition up to 4 (coupling conditions included)."""
import itertools
import numpy as np
E = np.zeros((6, 6)); I = np.zeros((6, 6))
c = np.array([0, 1 / 2, 83 / 250, 31 / 50, 17 / 20, 1.0])
E[1, 0] = 1 / 2
E[2, :2] = 13861 / 62500, 6889 / 62500
E[3, :3] = -116923316275 / 2393684061468, -2731218467317 / 15368042101831, 9408046702089 / 11113171139209
E[4, :4] = -451086348788 / 2902428689909, -2682348792572 / 7519795681897, 12662868775082 / 11960479115383, 3355817975965 / 11060851509271
E[5, :5] = 647845179188 / 3216320057751, 73281519250 / 8382639484533, 552539513391 / 3454668386233, 3354512671639 / 8306763924573, 4040 / 17871
I[1, :2] = 1 / 4, 1 / 4
I[2, :3] = 8611 / 62500, -1743 / 31250, 1 / 4
I[3, :4] = 5012029 / 34652500, -2922 / 71825, 0, 1 / 4                       # a42, a43 corrected below if the row sum fails
I[3, 1], I[3, 2] = -654441 / 2922500, 174375 / 388108
I[4, :5] = 15267082809 / 155376265600, -71443401 / 120774400, 730878875 / 902184768, 2285395 / 8070912, 1 / 4
I[5, :6] = 82889 / 524892, 0, 15625 / 83664, 69875 / 102672, -2260 / 8211, 1 / 4
b = I[5].copy()
bh = np.array([4586570599 / 29645900160, 0, 178811875 / 945068544, 814220225 / 1159782912, -3700637 / 11593932, 61727 / 225920])


def check(show=False):
    worst = [abs(E.sum(1) - c).max(), abs(I.sum(1) - c).max(), abs(b.sum() - 1), abs(bh.sum() - 1)]
    for w, order in ((b, 4), (bh, 3)):
        r = [w @ c - 1 / 2, w @ c ** 2 - 1 / 3]
        r += [w @ A @ c - 1 / 6 for A in (E, I)]
        if order == 4:
            r += [w @ c ** 3 - 1 / 4]
            r += [w @ (c * (A @ c)) - 1 / 8 for A in (E, I)]
            r += [w @ A @ c ** 2 - 1 / 12 for A in (E, I)]
            r += [w @ A @ B @ c - 1 / 24 for A, B in itertools.product((E, I), repeat=2)]
        worst.append(np.abs(r).max())
    if show:
        print("row sums E, I; sums b, bh; order conditions b (4), bh (3):", " ".join("%.1e" % w for w in worst))
        z = -1e12                                                              # L-stability of the implicit part
        print("implicit part, amplification at z = -1e12: %.1e" % (1 + z * b @ np.linalg.solve(np.eye(6) - z * I, np.ones(6))))
    return max(worst)


if __name__ == "__main__":
    check(True)
