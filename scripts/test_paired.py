import unittest

from paired import reconcile, transfer, resample


class Checks(unittest.TestCase):
    def test_rounding(self):
        rows = [dict(seed=i,experiment=str(i),accuracy=v) for i,v in enumerate((.3,.5))]
        self.assertEqual(reconcile(40.005,rows,2),"matched")
        self.assertEqual(reconcile(40.006,rows,2),"different")
        self.assertEqual(reconcile(40,rows[:1],2),"count")
        self.assertEqual(reconcile(40,[rows[0],rows[0]],2),"duplicate")
        self.assertEqual(reconcile(40,[rows[0],dict(rows[1],accuracy=None)],2),"missing")

    def test_transfer(self):
        w = dict(a=.6,b=.4)
        self.assertAlmostEqual(transfer(w,dict(a=3,b=-1))["mass"],.35)
        self.assertIsNone(transfer(w,dict(a=1,b=1)))
        self.assertEqual(transfer(w,dict(a=1,b=-3))["mass"],0)

    def test_pairing(self):
        control = {(m,t):[dict(accuracy=.2)]*2 for t in range(6) for m in range(4)}
        candidate = {key:[dict(accuracy=.3)]*3 for key in control}
        weights = dict.fromkeys(range(6),1/6)
        result = resample(candidate,control,weights,draws=200)
        for key in ("cell","grouped"):
            self.assertAlmostEqual(result[key]["mean"],10)
            self.assertEqual(result[key]["nonpositive"],0)
        control.pop((0,0))
        with self.assertRaises(ValueError):
            resample(candidate,control,weights,draws=200)


if __name__=="__main__":
    unittest.main()
