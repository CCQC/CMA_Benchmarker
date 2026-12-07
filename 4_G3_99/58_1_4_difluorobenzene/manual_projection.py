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
            [1,-1, 1,-1, 1,-1],
            [2, 1,-1,-2,-1, 1],
            [0, 1, 1, 0,-1,-1],
            [2,-1,-1, 2,-1,-1],
            [0, 1,-1, 0, 1,-1],
        ]).T)
        # 6-7
        ch_2str = normalize(np.array([
            [1, 1],
            [1,-1]
        ]).T)
        # 8-11
        ch_4str = normalize(np.array([
            [1, 1, 1, 1],
            [1, 1,-1,-1],
            [1,-1, 1,-1],
            [1,-1,-1, 1]
        ]).T)
        # 12-14, 21-23
        cyc6_angtor = normalize(np.array([
            [1,-1, 1,-1, 1,-1],
            [2,-1,-1, 2,-1,-1],
            [0, 1,-1, 0, 1,-1]
        ]).T)
        # 15-16
        ch_2ang = normalize(np.array([
            [1,-1, 1,-1],
            [1,-1,-1, 1]
        ]).T)
        # 17-20
        ch_4ang = normalize(np.array([
            [1,-1, 1,-1, 1,-1, 1,-1],
            [1,-1, 1,-1,-1, 1,-1, 1],
            [1,-1,-1, 1, 1,-1,-1, 1],
            [1,-1,-1, 1,-1, 1, 1,-1]
        ]).T)

        # cc_2tor = normalize(np.array([
        #     [1, 1],
        #     [1,-1]
        # ]).T)
        # 24-25
        ch_2oop = normalize(np.array([
            [1, 1],
            [1,-1],
        ]).T)
        # 26-29
        ch_4oop = normalize(np.array([
            [1, 1, 1, 1],
            [1, 1,-1,-1],
            [1,-1, 1,-1],
            [1,-1,-1, 1]
        ]).T)

        Proj = block_diag(cc_6str, ch_2str, ch_4str, cyc6_angtor, ch_2ang, ch_4ang, cyc6_angtor, ch_2oop, ch_4oop)

        self.Proj = Proj

        self.sym_sort = np.array([
            [0, 4, 6, 8, 13, 17],
            [27],
            [21, 25, 28],
            [5, 11, 14, 16, 20],
            [22, 29],
            [3, 7, 10, 12, 19],
            [1, 2, 9, 15, 18],
            [23, 24, 26],
        ], dtype=object)

def normalize(mat):
    return 1/norm(mat, axis=0)*mat


if __name__ == "__main__":
    np.set_printoptions(linewidth=400, precision=2, threshold=100000)
    p = Projection([])
    p.run()
    print(p.Proj)
