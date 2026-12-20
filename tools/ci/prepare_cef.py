#!/usr/bin/env python3
# Copyright (c) 2026 The Chromium Embedded Framework Authors. All rights
# reserved. Use of this source code is governed by a BSD-style license that
# can be found in the LICENSE file.
"""Fetch, repackage and pre-seed this fork's codec-enabled CEF archive.

This fork builds JCEF only against our own codec-enabled CEF 151.2.3
distributions (ivRooom/BoCEFwPC builds with proprietary codecs enabled).
Upstream DownloadCEF.cmake expects a beta-channel archive
(cef_binary_<version>_<platform>_beta.tar.bz2) pinned by SHA1, while
BoCEFwPC publishes a minimal-channel archive. This script bridges the
two without publishing a new release:

  1. Download the BoCEFwPC minimal archive and verify it against the
     SHA-256 pinned below (the trust anchor for everything after).
  2. Repackage it into the beta layout. The repackaging is byte-for-byte
     deterministic (members sorted by name, ownership zeroed, timestamps
     taken from the source archive), so the SHA1 of the result is stable
     across machines and must equal the pin in cmake/DownloadCEF.cmake.
  3. Place the beta archive in third_party/cef/, where DownloadCEF.cmake
     finds it as a verified cached archive and skips its own download
     (whose URL points at this fork's cef-distrib release, published
     separately).

Usage:
  prepare_cef.py <linux64|windows64> [--minimal PATH] [--output PATH]

--minimal reuses an already downloaded minimal archive instead of
downloading it (its SHA-256 is still verified). --output overrides the
pre-seed destination, which defaults to
<repository root>/third_party/cef/<beta archive name>.
"""

import argparse
import bz2
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request

CEF_VERSION = '151.2.3+g89cd581+chromium-151.0.7922.34'

BOCEFWPC_RELEASE_URL = (
    'https://github.com/ivRooom/BoCEFwPC/releases/download/' + CEF_VERSION)

# SHA-256 of the BoCEFwPC minimal archives, as published in the release's
# .sha256 assets. These are the trust anchor for the repackaging below.
MINIMAL_SHA256 = {
    'linux64':
        '5788bd6f0663b79fa23b5656b7c16076405ac26506a036669a4a823fa8ec20aa',
    'windows64':
        '55c403a1e2f9255fe016537db4ed8d750ecf82fb4644e5cf0f020d9746b56d27',
}

# Paths _cef_validate_distribution requires for the beta layout, minus
# the Debug/ entries our Release-only distribution legitimately lacks
# (mirrors the fork patch in cmake/DownloadCEF.cmake).
REQUIRED_PATHS = {
    'linux64': (
        'README.txt',
        'CMakeLists.txt',
        'cmake/FindCEF.cmake',
        'cmake/cef_macros.cmake',
        'cmake/cef_variables.cmake',
        'include/cef_app.h',
        'include/cef_api_versions.h',
        'include/cef_version.h',
        'libcef_dll/CMakeLists.txt',
        'Release/chrome-sandbox',
        'Release/libcef.so',
        'Release/libEGL.so',
        'Release/libGLESv2.so',
        'Release/libvk_swiftshader.so',
        'Release/v8_context_snapshot.bin',
        'Resources/chrome_100_percent.pak',
        'Resources/chrome_200_percent.pak',
        'Resources/resources.pak',
        'Resources/icudtl.dat',
        'Resources/locales/en-US.pak',
    ),
    'windows64': (
        'README.txt',
        'CMakeLists.txt',
        'cmake/FindCEF.cmake',
        'cmake/cef_macros.cmake',
        'cmake/cef_variables.cmake',
        'include/cef_app.h',
        'include/cef_api_versions.h',
        'include/cef_version.h',
        'libcef_dll/CMakeLists.txt',
        'Release/libcef.dll',
        'Release/libcef.lib',
        'Release/libEGL.dll',
        'Release/libGLESv2.dll',
        'Release/dxcompiler.dll',
        'Release/dxil.dll',
        'Release/v8_context_snapshot.bin',
        'Resources/chrome_100_percent.pak',
        'Resources/chrome_200_percent.pak',
        'Resources/resources.pak',
        'Resources/icudtl.dat',
        'Resources/locales/en-US.pak',
    ),
}

_CHUNK = 1024 * 1024


class PrepareError(RuntimeError):
  """Raised when any verification in the prepare pipeline fails."""


def hash_file(path, algorithm):
  digest = hashlib.new(algorithm)
  with open(path, 'rb') as stream:
    while True:
      chunk = stream.read(_CHUNK)
      if not chunk:
        break
      digest.update(chunk)
  return digest.hexdigest()


def download(url, destination):
  request = urllib.request.Request(
      url, headers={'User-Agent': 'jcef-rinku-prepare-cef'})
  failures = []
  for attempt in range(3):
    try:
      with urllib.request.urlopen(request) as response:
        with open(destination, 'wb') as stream:
          shutil.copyfileobj(response, stream, _CHUNK)
      return
    except Exception as exc:  # noqa: BLE001 - retried, then reported whole
      failures.append('attempt {}: {}'.format(attempt + 1, exc))
      destination.unlink(missing_ok=True)
  raise PrepareError('Download failed for {}:\n{}'.format(
      url, '\n'.join(failures)))


def expected_beta_sha1(repository_root, platform):
  """Read the platform's pinned beta archive SHA1 from DownloadCEF.cmake."""
  cmake_text = (repository_root / 'cmake' / 'DownloadCEF.cmake').read_text(
      encoding='utf-8')
  pattern = (r'platform STREQUAL "' + platform + r'"\)\s*\n\s*'
             r'set\(_expected_sha1 "([0-9a-f]{40})"\)')
  match = re.search(pattern, cmake_text)
  if match is None:
    raise PrepareError(
        'No codec-enabled CEF pin for {} found in cmake/DownloadCEF.cmake; '
        'this checkout does not carry the fork patch.'.format(platform))
  return match.group(1)


def _beta_name(name, minimal_root, beta_root):
  if name == minimal_root or name == minimal_root + '/':
    return beta_root + name[len(minimal_root):]
  prefix = minimal_root + '/'
  if not name.startswith(prefix):
    raise PrepareError(
        'Archive entry {!r} is outside the {} root'.format(name, minimal_root))
  return beta_root + '/' + name[len(prefix):]


def repackage(minimal_archive, platform, beta_archive):
  """Rewrite a minimal archive into the beta layout, deterministically.

  Determinism is a hard requirement: the SHA1 of the output is pinned in
  cmake/DownloadCEF.cmake and tools/distrib/distribution.py. Members are
  sorted by name, ownership is zeroed, and modes/timestamps come from the
  source archive, so the output bytes depend only on the (SHA-256
  verified) input bytes.
  """
  minimal_root = 'cef_binary_{}_{}_minimal'.format(CEF_VERSION, platform)
  beta_root = 'cef_binary_{}_{}_beta'.format(CEF_VERSION, platform)
  with tempfile.TemporaryDirectory(prefix='cef-repack-') as spool_dir:
    spool_dir = Path(spool_dir)
    entries = []
    # Stream the source in a single pass: random access into a bzip2
    # archive re-decompresses from the start for almost every member.
    with tarfile.open(minimal_archive, 'r|bz2') as source:
      for index, member in enumerate(source):
        new_name = _beta_name(member.name, minimal_root, beta_root)
        spool_path = None
        if member.isfile():
          spool_path = spool_dir / '{:06d}.bin'.format(index)
          extracted = source.extractfile(member)
          if extracted is None:
            raise PrepareError('Cannot read archive member ' + member.name)
          with open(spool_path, 'wb') as spool:
            shutil.copyfileobj(extracted, spool, _CHUNK)
        elif not (member.isdir() or member.issym() or member.islnk()):
          raise PrepareError('Unsupported archive member type for {}: {}'
                             .format(member.name, member.type))
        entries.append((new_name, member, spool_path))
    entries.sort(key=lambda entry: entry[0])
    with open(beta_archive, 'wb') as raw_stream:
      with bz2.BZ2File(raw_stream, 'wb', compresslevel=9) as bz_stream:
        with tarfile.open(fileobj=bz_stream,
                          mode='w',
                          format=tarfile.GNU_FORMAT) as target:
          for new_name, member, spool_path in entries:
            info = tarfile.TarInfo(new_name)
            info.type = member.type
            info.mode = member.mode
            info.mtime = int(member.mtime)
            info.uid = 0
            info.gid = 0
            info.uname = ''
            info.gname = ''
            info.linkname = member.linkname
            if member.isfile():
              info.size = member.size
              with open(spool_path, 'rb') as spool:
                target.addfile(info, spool)
            else:
              info.size = 0
              target.addfile(info)


def validate_beta_archive(beta_archive, platform):
  """Mirror the layout checks DownloadCEF performs before extraction."""
  beta_root = 'cef_binary_{}_{}_beta'.format(CEF_VERSION, platform)
  names = set()
  readme_prefix = None
  header_prefix = None
  with tarfile.open(beta_archive, 'r|bz2') as archive:
    for member in archive:
      if member.name.endswith('/.jcef-cef-provenance'):
        raise PrepareError('Archive must not contain the provenance marker')
      names.add(member.name.rstrip('/'))
      if member.name == beta_root + '/README.txt':
        extracted = archive.extractfile(member)
        readme_prefix = extracted.read(8192) if extracted else None
      elif member.name == beta_root + '/include/cef_version.h':
        extracted = archive.extractfile(member)
        header_prefix = extracted.read(8192) if extracted else None
  if beta_root not in names:
    raise PrepareError('Archive root {} is missing'.format(beta_root))
  for relative in REQUIRED_PATHS[platform]:
    if beta_root + '/' + relative not in names:
      raise PrepareError('Required path missing from archive: ' + relative)
  if readme_prefix is None or ('CEF Version:      ' +
                               CEF_VERSION).encode() not in readme_prefix:
    raise PrepareError('README.txt does not identify CEF ' + CEF_VERSION)
  if header_prefix is None or ('#define CEF_VERSION "' + CEF_VERSION +
                               '"').encode() not in header_prefix:
    raise PrepareError(
        'include/cef_version.h does not identify CEF ' + CEF_VERSION)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('platform', choices=sorted(MINIMAL_SHA256))
  parser.add_argument('--minimal', type=Path, default=None,
                      help='reuse an already downloaded minimal archive')
  parser.add_argument('--output', type=Path, default=None,
                      help='destination for the beta archive')
  args = parser.parse_args(argv)

  platform = args.platform
  repository_root = Path(__file__).resolve().parents[2]
  beta_filename = 'cef_binary_{}_{}_beta.tar.bz2'.format(CEF_VERSION, platform)
  output = args.output or (
      repository_root / 'third_party' / 'cef' / beta_filename)
  pinned_sha1 = expected_beta_sha1(repository_root, platform)

  with tempfile.TemporaryDirectory(prefix='prepare-cef-') as work_dir:
    work_dir = Path(work_dir)
    if args.minimal is not None:
      minimal_archive = args.minimal
    else:
      minimal_archive = work_dir / (
          'cef_binary_{}_{}_minimal.tar.bz2'.format(CEF_VERSION, platform))
      download(BOCEFWPC_RELEASE_URL + '/' + minimal_archive.name,
               minimal_archive)
    actual_sha256 = hash_file(minimal_archive, 'sha256')
    if actual_sha256 != MINIMAL_SHA256[platform]:
      raise PrepareError(
          'Minimal archive SHA-256 mismatch for {}: expected {}, got {}'
          .format(platform, MINIMAL_SHA256[platform], actual_sha256))
    beta_archive = work_dir / beta_filename
    repackage(minimal_archive, platform, beta_archive)
    validate_beta_archive(beta_archive, platform)
    actual_sha1 = hash_file(beta_archive, 'sha1')
    if actual_sha1 != pinned_sha1:
      raise PrepareError(
          'Repackaged archive SHA-1 mismatch for {}: DownloadCEF.cmake pins '
          '{}, repackaging produced {}. The repackaging must stay '
          'byte-for-byte deterministic; do not update the pin to match a '
          'one-off result.'.format(platform, pinned_sha1, actual_sha1))
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(beta_archive, output)
  print('Pre-seeded codec-enabled CEF {} archive:'.format(platform))
  print('  path: {}'.format(output))
  print('  sha1: {}'.format(actual_sha1))
  return 0


if __name__ == '__main__':
  try:
    sys.exit(main())
  except PrepareError as error:
    print('prepare_cef: error: {}'.format(error), file=sys.stderr)
    sys.exit(1)
