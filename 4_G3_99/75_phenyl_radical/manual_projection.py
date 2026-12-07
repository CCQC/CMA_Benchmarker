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
        # 6, 24
        unc = np.eye(1)
        # 0-5
        cc_6str = normalize(np.array([
            [1, 1, 1, 1, 1, 1],
            [1,-1, 1,-1, 1,-1],
            [2, 1,-1,-2,-1, 1],
            [0, 1, 1, 0,-1,-1],
            [2,-1,-1, 2,-1,-1],
            [0, 1,-1, 0, 1,-1],
        ]).T)
        # 7-8, 9-10
        ch_2str = normalize(np.array([
            [1, 1],
            [1,-1]
        ]).T)
        # 11-13
        cyc_6ang = normalize(np.array([
            [1,-1, 1,-1, 1,-1],
            [2,-1,-1, 2,-1,-1],
            [0, 1,-1, 0, 1,-1]
        ]).T)
        # 14
        ch_ang = normalize(np.array([
            [1,-1]
        ]).T)
        # 14-16
        # ch_3ang = normalize(np.array([
            # [1,-1, 1,-1, 1,-1],
            # [0, 0, 1,-1,-1, 1],
            # [2,-2,-1, 1,-1, 1],
        # ]).T)
        # 17-18
        # ch_2ang = normalize(np.array([
            # [1,-1, 1,-1],
            # [1,-1,-1, 1]
        # ]).T)
        # 15-18
        ch_4ang = normalize(np.array([
            [1,-1,-1, 1, 1,-1,-1, 1],
            [1,-1, 1,-1, 1,-1, 1,-1],
            [1,-1,-1, 1,-1, 1, 1,-1],
            [1,-1, 1,-1,-1, 1,-1, 1]
        ]).T)
        # 19-21
        cyc_6tor = normalize(np.array([
            [1,-1, 1,-1, 1,-1],
            [2,-1,-1, 2,-1,-1],
            [0,-1, 1, 0,-1, 1]
        ]).T)
        # 22-23
        cc_2tor = normalize(np.array([
            [1, 1],
            [1,-1]
        ]).T)
        # 25-26
        ch_4oop_sym = normalize(np.array([
            [1, 1, 1, 1],
            [1, 1,-1,-1]
        ]).T)

        Proj = block_diag(cc_6str,unc,ch_2str,ch_2str,cyc_6ang,ch_ang,ch_4ang,cyc_6tor,cc_2tor,unc, ch_4oop_sym)

        self.Proj = Proj

        self.sym_sort = np.array([
            [0, 3, 4, 6, 7, 9, 11, 12, 15, 17],
            [20, 22, 26],
            [1, 2, 5, 8, 10, 13, 14, 16, 18],
            [19, 21, 23, 24, 25],
        ], dtype=object)

def normalize(mat):
    return 1/norm(mat, axis=0)*mat


if __name__ == "__main__":
    np.set_printoptions(linewidth=400, precision=2, threshold=100000)
    p = Projection([])
    p.run()
    print(p.Proj)
