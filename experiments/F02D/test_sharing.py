import numpy as np
from sharing_fireworks import SharingConfig,optimize_sharing
from spatial_fireworks import SpatialConfig,optimize_spatial
from extension import OLD,W
from prospective import prospective_data
for _,name,a in [OLD[0],OLD[-1],*list(prospective_data())]:
    for seed in range(3):
        h,o=optimize_sharing(W,lambda p:-a[p],500,seed,SharingConfig())
        ref,r=optimize_spatial(W,lambda p:-a[p],500,seed,SpatialConfig(dense_frontier=True))
        assert np.array_equal(o.ids,r.ids) and np.array_equal(h,ref)
        for mode in ('relay','transport','consensus','hybrid'):
            observed=set()
            def obj(p):
                assert p not in observed and 0<=p<len(a)
                observed.add(p);return -a[p]
            h,o=optimize_sharing(W,obj,500,seed,SharingConfig(sharing=mode),True)
            assert len(observed)==500
            seen=set()
            for event in o.trace:
                if event['event']=='query':
                    assert event['point'] not in seen
                    seen.add(event['point'])
                if event['event']=='sharing':
                    assert event['point'] not in seen and event['anchor'] in seen
                    assert set(event['donors'])<=seen
            assert o.stats['share_paid']<=o.stats['global_queries']
            assert o.stats['share_paid']==sum(o.stats[s+'_paid'] for s in ('relay','transport','consensus'))
            for c,z in enumerate(o.elite):
                if z>=0:
                    assert o.cell(z)==c and o.f[z]==max(o.f[p] for p in observed if o.cell(p)==c)
            for c,p in enumerate(o.secant_end):
                if p>=0:assert o.cell(p)==c and o.f[p]>o.f[o.secant_origin[c]]
print('PASS: 33 exact disabled replays, 132 active runs; objective uniqueness, causal donors, archive and budget invariants.')
# Verify probability-zero active archive leaves the original stream unchanged.
for seed in range(5):
    a=OLD[0][2]
    h,o=optimize_sharing(W,lambda p:-a[p],500,seed,SharingConfig(sharing='hybrid',share_probability=0))
    ref,r=optimize_spatial(W,lambda p:-a[p],500,seed,SpatialConfig(dense_frontier=True))
    assert np.array_equal(o.ids,r.ids) and np.array_equal(h,ref)
# Extreme budget & small grids: all methods terminate even when no proposal exists.
for width in (4,8,11):
    for B in (1,width*width):
        for mode in ('off','relay','transport','consensus','hybrid'):
            for v in (0.,1.):
                h,o=optimize_sharing(width,lambda p,v=v:v,B,123,SharingConfig(sharing=mode))
                assert len(np.unique(o.ids))==B and (h==v).all()
print('PASS: 5 zero-probability exact replays and 60 constant-objective small-grid edge runs.')
