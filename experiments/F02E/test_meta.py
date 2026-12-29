from adaptive_sharing import *
from extension import OLD,W
from fresh_e import fresh_e
for _,_,a in [OLD[0],OLD[-1],*list(fresh_e())]:
    for seed in range(2):
        for policy in ['phase','gated','credit']:
            seen=set()
            def fun(z):
                assert z not in seen
                seen.add(z);return -a[z]
            h,o=optimize_meta(W,fun,500,seed,MetaConfig(policy=policy),True)
            before=set()
            for evt in o.trace:
                if evt['event']=='query':before.add(evt['point'])
                if evt['event']=='sharing':assert evt['point'] not in before and set(evt['donors'])<=before
            assert len(seen)==500
            ref,r=optimize_sharing(W,lambda z:-a[z],500,seed,SharingConfig(sharing='hybrid',share_probability=0))
            zero,z=optimize_meta(W,lambda z:-a[z],500,seed,MetaConfig(policy=policy,share_probability=0))
            assert np.array_equal(z.ids,r.ids) and np.array_equal(ref,zero)
for w in [4,8]:
    for p in ['phase','gated','credit']:
        h,o=optimize_meta(w,lambda z:0.,w*w,123,MetaConfig(policy=p))
        assert len(np.unique(o.ids))==w*w
print('PASS: 66 active runs, 66 sharing-disabled replays, 6 constant-grid exhaustion checks')
