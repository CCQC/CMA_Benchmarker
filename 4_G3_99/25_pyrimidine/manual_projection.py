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

        # 0-5
        cc_6str = normalize(np.array([
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # 6-7, 20-21
        unc = np.eye(1)
        # 8-9
        ch_2str = normalize(np.array([
            [1, 1],
            [1, -1]
        ]).T)
        # 10-12
        cyc_6ang = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # # 13-14
        # ch_ang = normalize(np.array([
            # [1, -1]
        # ]).T)
        # # 15-16
        # ch_2ang = normalize(np.array([
            # [1, -1, 1, -1],
            # [1, -1, -1, 1]
        # ]).T)
        # 13-15
        ch_3ang = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [2, -2,-1,  1,-1,  1],
            [0,  0, 1, -1,-1,  1],
        ]).T)
        # 16
        ch_ang = normalize(np.array([
            [1, -1]
        ]).T)
        # 17-19
        cyc_6tor = normalize(np.array([
            [1,-1, 1,-1, 1,-1],
            [2,-1,-1, 2,-1,-1],
            [0, 1,-1, 0, 1,-1]
        ]).T)
        # 22-23
        ch_2oop = normalize(np.array([
            [1, 1],
            [1, -1],
        ]).T)

        # Proj = block_diag(cc_6str, unc, unc, ch_2str, cyc_6ang,
                          # ch_ang, ch_ang, ch_2ang, cyc_6tor, unc, unc, ch_2oop)
        Proj = block_diag(cc_6str, unc, unc, ch_2str, cyc_6ang,
                           ch_3ang, ch_ang, cyc_6tor, unc, unc, ch_2oop)

        self.Proj = Proj

        self.sym_sort = np.array([
            [0, 3, 4, 6, 7, 8, 10, 11, 15],
            [18, 23],
            [1, 2, 5, 9, 12, 13, 14, 16],
            [17, 19, 20, 21, 22],
        ], dtype=object)

def normalize(mat):
    return 1/norm(mat, axis=0)*mat


if __name__ == "__main__":
    np.set_printoptions(linewidth=400, precision=2, threshold=100000)
    p = Projection([])
    p.run()
    print(p.Proj)
