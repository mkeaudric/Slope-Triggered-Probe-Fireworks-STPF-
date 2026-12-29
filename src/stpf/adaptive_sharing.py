"""F02E: phase prior, evidence gating and online credit assignment.
Fixed before running. No hidden objective values; same restart budget.
"""
from dataclasses import dataclass
import numpy as np
from .sharing_fireworks import SharingConfig,SharingFireworks,optimize_sharing
MODES=('relay','transport','consensus')

@dataclass(frozen=True)
class MetaConfig(SharingConfig):
    sharing:str='hybrid'
    policy:str='phase'  # phase, gated, credit
    cooldown_updates:int=4
    stagnation:int=45
    decay:float=.9
    credit_strength:float=3.

class MetaFireworks(SharingFireworks):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.cfg.policy not in ('phase','gated','credit'):raise ValueError(self.cfg.policy)
        self.failed_at=-10**9
        self.last_best=0
        self.credit=np.zeros(3)
        self.exposure=np.zeros(3)
        self.stats.update(consensus_cooldown=0,substituted=0,phase_early=0,phase_middle=0,phase_late=0,
                          stagnant_slots=0,credit_updates=0)
    def query(self,z,kind,origin=None):
        old=self.best
        v=super().query(z,kind,origin)
        if v>old:self.last_best=self.t
        if self.cfg.policy=='credit' and kind.startswith('shared_'):
            i=MODES.index(kind.removeprefix('shared_'))
            # Utility uses only already observed fitness and the current paid query.
            # Anchor improvements have smaller weight than incumbent improvements.
            reward=1. if v>old else .35 if v>self.f[origin] else .05
            self.learn(i,reward)
        return v
    def learn(self,i,reward):
        self.credit[i]=self.cfg.decay*self.credit[i]+reward
        self.exposure[i]=self.cfg.decay*self.exposure[i]+1.
        self.stats['credit_updates']+=1
    def weights(self):
        p=self.t/self.budget
        if p<.2:
            w=np.array([.15,.15,.70]);phase='early'
        elif p<.6:
            w=np.array([.40,.40,.20]);phase='middle'
        else:
            w=np.array([.60,.35,.05]);phase='late'
        self.stats['phase_'+phase]+=1
        if self.cfg.policy!='phase' and self.t-self.last_best>=self.cfg.stagnation:
            # When incumbent stalls, prefer transport over elite-to-elite contraction.
            w=np.array([.25,.65,.10]);self.stats['stagnant_slots']+=1
        if self.cfg.policy=='credit':
            # Shrunk, discounted payoff, with bounded positive phase probabilities.
            estimate=(self.credit+.25)/(self.exposure+1.)
            w*=np.exp(self.cfg.credit_strength*(estimate-.25))
        if self.cfg.policy!='phase' and self.stats['archive_updates']-self.failed_at<self.cfg.cooldown_updates:
            w[2]=0;self.stats['consensus_cooldown']+=1
        return w/w.sum()
    def proposal(self):
        # Exactly one sharing opportunity; at most one fallback sharing arm
        # in gated variants. A failed arm consumes no objective evaluation.
        w=self.weights();i=int(self.share_rng.choice(3,p=w));e=self.elites()
        self.stats['share_attempt']+=1
        for n in range(2 if self.cfg.policy!='phase' else 1):
            mode=MODES[i]
            self.stats[mode+'_attempt']+=1
            p=getattr(self,mode)(e)
            if p is not None:return mode,p
            if self.cfg.policy=='credit':self.learn(i,0.)
            if mode=='consensus':self.failed_at=self.stats['archive_updates']
            if n==0 and self.cfg.policy!='phase':
                # If the selected arm cannot produce a proposal, try one other
                # spatial arm, not an unrestricted extra evaluation.
                self.stats['substituted']+=1
                w[2]=0;w[i]=0
                i=int(self.share_rng.choice(3,p=w/w.sum()))
        self.stats['share_fallback']+=1
        return None

def optimize_meta(width,oracle,budget=500,seed=0,config=MetaConfig(),trace=False):
    opt=MetaFireworks(width,oracle,budget,np.random.default_rng(seed),config,trace,
                     np.random.default_rng(np.random.SeedSequence([seed,40204])))
    h=np.fromiter(opt.run(),float,count=budget)
    assert opt.t==budget and opt.seen.sum()==budget and np.all(np.diff(h)>=0)
    assert np.array_equal(np.flatnonzero(opt.frontier),np.array(sorted(opt.pending),dtype=int))
    assert opt.stats['share_paid']+opt.stats['share_fallback']==opt.stats['share_attempt']
    assert sum(opt.stats[m+'_paid'] for m in MODES)==opt.stats['share_paid']
    assert sum(opt.stats[m+'_attempt'] for m in MODES)==opt.stats['share_attempt']+opt.stats['substituted']
    return h,opt
