#!/usr/bin/env python3
"""Verify a requested delivery's shards and optional member bytes, without extraction.

Checksums establish agreement with a trusted manifest, not authorship, legal
redistribution permission, label quality or safety. This tool never downloads,
executes pickle/checkpoints, writes data or commands a simulator.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(value):
    if (not isinstance(value,str) or not value or '\\' in value or '\0' in value or
            ':' in value or value.startswith('/')):
        raise ValueError('Expected a portable relative file name')
    path=PurePosixPath(value)
    if any(p in ('','.','..') for p in value.split('/')) or str(path)!=value:
        raise ValueError('Expected a normalized relative file name')
    return value


def regular(root, value):
    path=root/relative(value)
    path.resolve(strict=True).relative_to(root)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Expected a regular delivery file')
    return path


def integer(value, name):
    if type(value) is not int or value<0:
        raise ValueError(name+' must be a nonnegative integer')
    return value


def sha(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):
        raise ValueError('Expected a lowercase SHA256')
    return value


def verify(bundle_path, contents=False):
    bundle_path=Path(bundle_path).resolve(strict=True)
    if not bundle_path.is_file() or not 0<bundle_path.stat().st_size<=4*1024*1024:
        raise ValueError('BUNDLE.json must be a nonempty file within 4 MiB')
    root=bundle_path.parent
    bundle=json.loads(bundle_path.read_text())
    if bundle.get('schema')!='morai-rp.delivery/v1':
        raise ValueError('Unknown delivery manifest schema')
    inventory=regular(root,bundle['files_manifest'])
    if inventory.stat().st_size>256*1024*1024:
        raise ValueError('File inventory exceeds 256 MiB')
    if digest(inventory)!=sha(bundle['files_manifest_sha256']):
        raise ValueError('File inventory checksum mismatch')
    expected={}
    payload_bytes=0
    with inventory.open('r',encoding='utf-8') as stream:
        while True:
            line=stream.readline(16385)
            if not line:
                break
            if len(line)>16384 or not line.strip():
                raise ValueError('Malformed or oversized inventory line')
            row=json.loads(line)
            name=relative(row['path'])
            if name in expected or len(expected)>=1_000_000:
                raise ValueError('Duplicate file or excessive inventory count')
            size=integer(row['bytes'],'file bytes')
            if size>2*1024**3:
                raise ValueError('Single member exceeds the supported 2 GiB bound')
            expected[name]=(size,sha(row['sha256']))
            payload_bytes+=size
    if len(expected)!=integer(bundle['file_count'],'file_count') or payload_bytes!=integer(
            bundle['uncompressed_bytes'],'uncompressed_bytes'):
        raise ValueError('Inventory counts differ from BUNDLE.json')
    shards=bundle.get('shards')
    if not isinstance(shards,list) or not shards or len(shards)>10000:
        raise ValueError('Expected a bounded nonempty shard list')
    seen=set()
    shard_names=set()
    archive_bytes=0
    for shard in shards:
        name=relative(shard['path'])
        if name in shard_names:
            raise ValueError('Duplicate shard path')
        shard_names.add(name)
        path=regular(root,name)
        if path.stat().st_size!=integer(shard['bytes'],'shard bytes') or digest(path)!=sha(shard['sha256']):
            raise ValueError('Shard checksum/size mismatch: '+name)
        archive_bytes+=path.stat().st_size
        if not contents:
            continue
        member_count=0
        member_bytes=0
        with tarfile.open(path,mode='r|gz') as archive:
            for member in archive:
                if (not member.isfile() or member.linkname or member.sparse is not None or
                        any(k.startswith('GNU.sparse') for k in member.pax_headers)):
                    raise ValueError('Nonregular/link/sparse archive member is not supported')
                member_name=relative(member.name)
                if member_name in seen or member_name not in expected:
                    raise ValueError('Duplicate or unexpected archive member')
                size,checksum=expected[member_name]
                if member.size!=size:
                    raise ValueError('Member size differs from trusted inventory')
                h=hashlib.sha256()
                total=0
                with archive.extractfile(member) as stream:
                    for block in iter(lambda:stream.read(4*1024*1024),b''):
                        total+=len(block)
                        if total>size:
                            raise ValueError('Member expanded beyond its declared size')
                        h.update(block)
                if total!=size or h.hexdigest()!=checksum:
                    raise ValueError('Member checksum mismatch: '+member_name)
                seen.add(member_name)
                member_count+=1
                member_bytes+=size
        if member_count!=integer(shard['file_count'],'shard file_count') or member_bytes!=integer(
                shard['uncompressed_bytes'],'shard uncompressed_bytes'):
            raise ValueError('Shard member totals differ from BUNDLE.json')
    if contents and seen!=set(expected):
        raise ValueError('One or more expected members were not found')
    return dict(schema='morai-rp.delivery-verification/v1',bundle_id=bundle['bundle_id'],
        passed=True,shards=len(shards),files=len(expected),uncompressed_bytes=payload_bytes,
        archive_bytes=archive_bytes,member_bytes_verified=contents,extracted=False,
        qualification='Checksum/container validation, not authenticity, rights, label quality or model accuracy')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--contents',action='store_true',help='Also stream-check every member; nothing is extracted')
    args=p.parse_args(argv)
    try:
        result=verify(args.bundle,args.contents)
    except (ValueError,KeyError,TypeError,OSError,tarfile.TarError) as error:
        p.exit(2,'Delivery verification failed: '+str(error)+'\n')
    print(json.dumps(result,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
