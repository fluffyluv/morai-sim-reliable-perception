import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest

SPEC=importlib.util.spec_from_file_location('delivery_verify',Path(__file__).parents[1]/'tools/verify_delivery.py')
VERIFY=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFY)


def bundle(tmp_path, members=None, inventory=None):
    members=members or [('data/one.txt',b'one',None)]
    if inventory is None:
        inventory=[dict(path=n,bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for n,v,_ in members]
    index=tmp_path/'FILES.jsonl'
    index.write_text(''.join(json.dumps(row)+'\n' for row in inventory))
    shard=tmp_path/'part-0001.tar.gz'
    with tarfile.open(shard,'w:gz') as archive:
        for name,payload,kind in members:
            info=tarfile.TarInfo(name)
            if kind=='link':
                info.type=tarfile.SYMTYPE
                info.linkname='/tmp/never-created'
                archive.addfile(info)
            else:
                info.size=len(payload)
                archive.addfile(info,io.BytesIO(payload))
    content=dict(schema='morai-rp.delivery/v1',bundle_id='synthetic-test',
        files_manifest='FILES.jsonl',files_manifest_sha256=VERIFY.digest(index),
        file_count=len(inventory),uncompressed_bytes=sum(x['bytes'] for x in inventory),
        shards=[dict(path=shard.name,bytes=shard.stat().st_size,sha256=VERIFY.digest(shard),
                     file_count=len(members),uncompressed_bytes=sum(len(v) for _,v,_ in members))])
    path=tmp_path/'BUNDLE.json'
    path.write_text(json.dumps(content))
    return path


def test_verify_shard_and_member_without_extracting(tmp_path):
    path=bundle(tmp_path)
    assert VERIFY.verify(path)['member_bytes_verified'] is False
    result=VERIFY.verify(path,contents=True)
    assert result['passed'] and result['files']==1 and result['extracted'] is False
    assert not (tmp_path/'data').exists()


@pytest.mark.parametrize('bad',['/absolute','../escape','data/../escape','data//x','./x','C:/x','x\\y'])
def test_unsafe_member_paths_are_rejected(tmp_path,bad):
    with pytest.raises(ValueError,match='relative'):
        VERIFY.verify(bundle(tmp_path,[(bad,b'one',None)]),contents=True)


def test_shard_checksum_change_is_rejected(tmp_path):
    path=bundle(tmp_path)
    with (tmp_path/'part-0001.tar.gz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError,match='Shard checksum'):
        VERIFY.verify(path)


def test_member_checksum_change_is_rejected(tmp_path):
    inventory=[dict(path='data/one.txt',bytes=3,sha256=hashlib.sha256(b'two').hexdigest())]
    with pytest.raises(ValueError,match='Member checksum'):
        VERIFY.verify(bundle(tmp_path,inventory=inventory),contents=True)


def test_symlink_member_is_rejected(tmp_path):
    with pytest.raises(ValueError,match='Nonregular'):
        VERIFY.verify(bundle(tmp_path,[('data/one.txt',b'', 'link')]),contents=True)


def test_duplicate_archive_members_are_rejected(tmp_path):
    inventory=[dict(path='data/one.txt',bytes=3,sha256=hashlib.sha256(b'one').hexdigest())]
    with pytest.raises(ValueError,match='Duplicate or unexpected'):
        VERIFY.verify(bundle(tmp_path,[('data/one.txt',b'one',None)]*2,inventory),contents=True)


def test_missing_member_is_rejected(tmp_path):
    inventory=[dict(path='data/one.txt',bytes=3,sha256=hashlib.sha256(b'one').hexdigest()),
               dict(path='data/two.txt',bytes=3,sha256=hashlib.sha256(b'two').hexdigest())]
    with pytest.raises(ValueError,match='not found'):
        VERIFY.verify(bundle(tmp_path,inventory=inventory),contents=True)
