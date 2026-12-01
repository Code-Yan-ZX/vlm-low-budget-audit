from PIL import Image
import numpy as np
import torch
from scripts.idea_sweep.augment_cache import shift_image,grid_correspondence,synthetic_options,evidence_group


def test_translation_correspondence_moves_real_landmark_and_excludes_lost_edge():
    image=Image.new('RGB',(128,128),(255,255,255))
    image.paste((0,0,0),(32,32,64,64))
    changed=shift_image(image,32,0)
    assert np.asarray(changed)[40,72].sum()==0
    correspondence=grid_correspondence(4,4,1,0)
    assert correspondence[5].item()==6
    assert correspondence[7].item()==-1
    assert (correspondence>=0).sum()==12


def test_grid_correspondence_has_no_duplicate_destinations():
    idx=grid_correspondence(32,32,-2,3)
    assert len(idx)==1024
    valid=idx[idx>=0]
    assert valid.unique().numel()==len(valid)==30*29


def test_mcq_uses_fit_rivals_and_preserves_all_alias_exclusions():
    item=dict(role='val',item_id='q1',question='Which company?',answers=['Acme','ACME'])
    result=synthetic_options(item,['ACME','Beta','Gamma','Delta','Longer company'])
    assert len(result['options'])==4
    assert result['options'][result['label']]=='Acme'
    assert sum(v.casefold()=='acme' for v in result['options'].values())==1
    assert synthetic_options(item,['ACME']) is None


def test_evidence_group_does_not_accept_answers_or_dataset_identity():
    assert evidence_group('How many people are in the picture?')=='counting'
    assert evidence_group('What is left of the circle?')=='spatial_relation'
    assert evidence_group('What is the date?')=='literal_reading'
