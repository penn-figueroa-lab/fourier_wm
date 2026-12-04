import os
from pathlib import Path
import pytest
from fourier.robotics_metrics import position_success
from fourier.runtime import file_hash, _file_hash_cached


def test_endpoint_reaching_does_not_confuse_initial_or_transient_success():
    path=[dict(object_position_error_m=x) for x in [.01,.05,.02,.06]]
    assert position_success(path)==dict(initially_satisfied=True,at25=False,by25=True)
    with pytest.raises(ValueError):position_success(path,float('nan'))


def test_hash_cache_detects_same_size_edits_even_with_restored_mtime(tmp_path):
    p=tmp_path/'data';p.write_bytes(b'abcd');before=p.stat()
    initial=file_hash(p)
    assert file_hash(p)==initial
    p.write_bytes(b'efgh');os.utime(p,ns=(before.st_atime_ns,before.st_mtime_ns))
    assert file_hash(p)!=initial
