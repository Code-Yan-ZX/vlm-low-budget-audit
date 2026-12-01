import pytest
from scripts.idea_sweep.input_queue import with_numeric_negative


def test_silver_digit_rival_is_distinct_from_all_human_aliases():
    item=dict(role='fit',answers=['181.1','181.2'])
    changed=with_numeric_negative(item)
    assert changed['silver_numeric_negative']=='181.3'
    assert 'silver_numeric_negative' not in item
    assert 'not independently verified' in changed['silver_numeric_negative_source']


def test_nonnumeric_answer_does_not_get_fake_negative_and_heldout_is_rejected():
    assert 'silver_numeric_negative' not in with_numeric_negative(dict(role='val',answers=['London']))
    with pytest.raises(ValueError):with_numeric_negative(dict(role='confirm',answers=['181.1']))
