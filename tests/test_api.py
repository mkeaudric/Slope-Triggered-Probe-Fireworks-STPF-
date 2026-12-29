import unittest
import numpy as np
from stpf import METHODS, minimize, maximize
from stpf.adaptive_sharing import optimize_meta, MetaConfig
from stpf.sharing_fireworks import optimize_sharing, SharingConfig

class TestAPI(unittest.TestCase):
    def test_all_policies(self):
        for method in METHODS:
            with self.subTest(method=method):
                calls = set()
                def loss(x, y):
                    self.assertTrue(0 <= x < 20 and 0 <= y < 20)
                    self.assertNotIn((x,y), calls)
                    calls.add((x,y))
                    return (x-13)**2+2*(y-6)**2
                result = minimize(loss, width=20, budget=100, seed=11, method=method)
                self.assertEqual(result.nfev, 100)
                self.assertEqual(len(calls), 100)
                self.assertEqual(set(map(tuple, result.evaluated)), calls)
                self.assertTrue(np.all(np.diff(result.history) <= 0))
                self.assertEqual(result.fun, (result.x[0]-13)**2+2*(result.x[1]-6)**2)
                self.assertEqual(result.fun, result.history[-1])
    def test_full_grid(self):
        for method in ("f01", "f02c", "f02e-credit"):
            result = maximize(lambda x,y: -(x-2)**2-(y-3)**2, width=4, budget=16, method=method)
            self.assertEqual(result.x, (2,3))
            self.assertEqual(result.fun, 0)
            self.assertEqual(result.nfev, 16)
            self.assertTrue(np.all(np.diff(result.history) >= 0))
    def test_raw_equivalence(self):
        w=32; b=200; seed=42
        def loss(x,y): return (x-9)**2+3*(y-21)**2
        for policy in ("phase","gated","credit"):
            wrapped=minimize(loss,width=w,budget=b,seed=seed,method="f02e-"+policy)
            history,state=optimize_meta(w,lambda z:-loss(z%w,z//w),b,seed,MetaConfig(policy=policy))
            np.testing.assert_array_equal(wrapped.history,-history)
            np.testing.assert_array_equal(wrapped.evaluated[:,0]+w*wrapped.evaluated[:,1],state.ids)
        r=minimize(loss,width=w,budget=b,seed=seed,method="f02d-relay")
        h,o=optimize_sharing(w,lambda z:-loss(z%w,z//w),b,seed,SharingConfig(sharing="relay"))
        np.testing.assert_array_equal(r.history,-h)
        np.testing.assert_array_equal(r.evaluated[:,0]+w*r.evaluated[:,1],o.ids)
    def test_input_validation(self):
        for kw in ({"width":3},{"budget":0},{"method":"unknown"},{"seed":-1}):
            with self.assertRaises(ValueError): minimize(lambda x,y:0,**kw)
    def test_trace(self):
        r=minimize(lambda x,y:x*x+y*y,width=12,budget=80,seed=5,trace=True)
        query_ids=[e["point"] for e in r.trace if e["event"]=="query"]
        self.assertEqual(len(query_ids),80)
        self.assertEqual(len(set(query_ids)),80)

if __name__ == "__main__":
    unittest.main()
