import torch
from aircraft_rl.objective import group_advantages,token_loss

def test_advantages_and_policy_gradient():
    a=group_advantages([0.,1.,.5,.5])
    assert abs(a.mean())<1e-6
    assert torch.equal(group_advantages([1.,1.,1.,1.]),torch.zeros(4))
    new=torch.tensor([-.8,-.8],requires_grad=True)
    old=new.detach().clone()
    loss,kl=token_loss(new,old,old,1.,0.,.2)
    loss.mean().backward()
    assert (new.grad<0).all() # gradient descent raises good-action probability
    assert torch.allclose(kl,torch.zeros_like(kl))

def test_clipping_and_kl():
    new=torch.tensor([0.],requires_grad=True);old=torch.tensor([-1.])
    loss,_=token_loss(new,old,old,1.,0.,.2)
    loss.backward();assert new.grad.item()==0
    _,kl=token_loss(new,old,old,1.,.02,.2)
    assert (kl>=0).all()


def test_equal_decimal_rewards_have_exactly_zero_advantage():
    from aircraft_rl.objective import group_advantages
    for size in (4, 7, 10):
        assert (group_advantages([0.1] * size) == 0).all()
