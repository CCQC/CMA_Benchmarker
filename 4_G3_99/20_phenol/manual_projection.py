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
        # 6-12, 17, 27-32
        unc = np.eye(1)
        # 0-5
        cc_6str = normalize(np.array([
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # 13-15
        cyc_6ang = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]).T)
        # 16
        cc3_ang_1 = normalize(np.array([
            [1, -1]
        ]).T)
        # Swap sym indices of last ind here and next one
        # 18-21
        ch_4ang = normalize(np.array([
            [1, -1,  1, -1,  1, -1,  1, -1],
            [1, -1, -1,  1,  1, -1, -1,  1],
            [1, -1,  1, -1, -1,  1, -1,  1],
            [1, -1, -1,  1, -1,  1,  1, -1],
        ]).T)
        
        # ch_3ang = normalize(np.array([
            # [1, -1, 1, -1, 1, -1],
            # [2, -2,-1,  1,-1,  1],
            # [0,  0, 1, -1,-1,  1],
        # ]).T)
        # 22
        ch_ang = normalize(np.array([
            [1, -1]
        ]).T)
        # 23-25
        cyc_6tor = normalize(np.array([
            [1, -1, 1, -1, 1, -1],
            [1, 0, -1, 1, 0, -1],
            [-1, 2, -1, -1, 2, -1],
        ]).T)
        # 26
        oh_rot = normalize(np.array([
            [1, 1]
        ]).T)

        Proj = block_diag(cc_6str, unc, unc, unc, unc, unc, unc, unc, cyc_6ang, cc3_ang_1, unc,
                          ch_4ang, ch_ang, cyc_6tor, oh_rot, unc, unc, unc, unc, unc, unc)

        self.Proj = Proj

        self.sym_sort = np.array([
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            [23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
        ], dtype=object)

def normalize(mat):
    return 1/norm(mat, axis=0)*mat


if __name__ == "__main__":
    np.set_printoptions(linewidth=400, precision=2, threshold=100000)
    p = Projection([])
    p.run()
    print(p.Proj)
