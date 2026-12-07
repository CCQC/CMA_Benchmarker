import numpy as np
from numpy.linalg import norm
from scipy.linalg import block_diag


class Projection(object):
    """
    This class is used to specify the manual projection matrix
    for CMA. It is stored as an object and is only needed when
    self.options.man_proj = True.
    """

    def __init__(self,  options):

        self.options = options

    def run(self):
        # 0, 11, 24, 29
        unc = np.eye(1)
        # 1-6
        cc_6str = normalize(np.array([
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # 7-8, 9-10
        ch_2str = normalize(np.array([
            [1, 1],
            [1, -1]
        ]).T)
        # 13-15
        cyc_6ang = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # 12
        cc3_ang_1 = normalize(np.array([
            [1, -1]
        ]).T)

        # ch_2ang = normalize(np.array([
            # [1, -1, 1, -1],
            # [1, -1, -1, 1]
        # ]).T)
        # 16-19
        ch_4ang = normalize(np.array([
            [1, -1, 1, -1, 1, -1,  1,-1],
            [1, -1, -1, 1, 1, -1, -1, 1],
            [1, -1, 1, -1,-1,  1, -1, 1],
            [1, -1, -1, 1,-1,  1,  1,-1],
        ]).T)
        # 20
        ch_ang = normalize(np.array([
            [1, -1]
        ]).T)
        # 21-23
        cyc_6tor = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [1, 0, -1, 1, 0, -1],
            [-1, 2, -1, -1, 2, -1],
        ]).T)
        # 25-26, 27-28
        ch_2oop = normalize(np.array([
            [1, 1],
            [1, -1],
        ]).T)

        # Proj = block_diag(unc, cc_6str, ch_2str, ch_2str, unc, cc3_ang_1, cyc_6ang,
                          # ch_2ang, ch_2ang, ch_ang, cyc_6tor, unc, ch_2oop, ch_2oop, unc)
        Proj = block_diag(unc, cc_6str, ch_2str, ch_2str, unc, cc3_ang_1, cyc_6ang,
                          ch_4ang, ch_ang, cyc_6tor, unc, ch_2oop, ch_2oop, unc)

        self.Proj = Proj

        self.sym_sort = np.array([
            [0, 1, 4, 5, 7, 9, 11, 13, 14, 16, 18],
            [23, 25, 27],
            [21, 22, 24, 26, 28, 29],
            [2, 3, 6, 8, 10, 12, 15, 17, 19, 20],
        ], dtype=object)

def normalize(mat):
    return 1/norm(mat, axis=0)*mat


if __name__ == "__main__":
    np.set_printoptions(linewidth=400, precision=2, threshold=100000)
    p = Projection([])
    p.run()
    print(p.Proj)
