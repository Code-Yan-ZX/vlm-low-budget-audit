import torch
from scripts.idea_sweep.routing import train_failure_head
from scripts.idea_sweep.systems import RepairBreakRouter,router_targets


def test_failure_head_learns_finite_separable_labels_without_answer_input():
    x=torch.tensor([[-2.],[-1.],[1.],[2.]])
    y=torch.tensor([0.,0.,1.,1.])
    model,history=train_failure_head(x,y,seed=11,steps=100)
    assert (model(x).squeeze(-1).sigmoid().round()==y).all()
    assert history[-1]['loss']<history[0]['loss']


def test_soft_metric_repair_break_targets_keep_reverse_damage():
    t=router_targets(torch.tensor([.2,1.,.8]),torch.tensor([.7,.1,.8]))
    assert torch.allclose(t,torch.tensor([[.5,0.],[0.,.9],[0.,0.]]))
