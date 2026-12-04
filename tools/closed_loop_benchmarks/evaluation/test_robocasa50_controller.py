import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
from evaluation.robocasa50_controller import body_target_to_site_rotvec

class PoseTest(unittest.TestCase):
    def test_hold_and_arbitrary_targets(self):
        rng=np.random.default_rng(29)
        offset=R.from_euler('z',-90,degrees=True)
        for _ in range(30):
            body=R.random(random_state=rng); site=body*offset
            hold=R.from_rotvec(body_target_to_site_rotvec(body.as_quat(),body.as_matrix(),site.as_matrix()))
            self.assertLess((hold.inv()*site).magnitude(),1e-7)
            target=R.random(random_state=rng)
            goal=R.from_rotvec(body_target_to_site_rotvec(target.as_quat(),body.as_matrix(),site.as_matrix()))
            self.assertLess((goal.inv()*target*offset).magnitude(),1e-7)

if __name__=='__main__':unittest.main()
