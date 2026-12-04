#!/usr/bin/env python3
"""Bit-for-bit comparison of two NetCDF files.

usage: python cmp_nc.py A B [--last] [--strict] [--json FILE] [label]
  default: every record of every record variable (same record count needed)
  --last : the last record of A against the last record of B
  --strict: variables only in one file, and variables whose dimension names
           differ, count as differences
  --json FILE: write the result to a new JSON file;
               an existing destination causes exit status 2
Exit status: 0 bit-identical, 1 differ, 2 error.
Variables only in one file are listed and skipped (unless --strict). Values are compared as
stored (no masking or scaling), so identical means identical bits: 0.0 and
-0.0, NaNs with different payloads, and different storage types differ
(byte order is not compared).
Prints max |A-B| per differing variable, and the number of points where only
one file holds a NaN. The record dimension is ocean_time or time in each file;
a file without either has no record variables."""
import json
import sys
import numpy as np
import netCDF4 as nc


def record_dim(ds):
    for name in ('ocean_time', 'time'):
        if name in ds.dimensions:
            return name
    return None


def describe(v, xa, ya):
    """Text for a variable whose stored bytes differ (same shape and type)."""
    if xa.dtype.kind in 'OSU':
        return '%s(values differ)' % v
    if xa.dtype.kind in 'iu':
        d = max(
            abs(int(a) - int(b))
            for a, b in zip(xa.ravel(), ya.ravel())
        )
        return '%s(max diff %.3e)' % (v, d)
    if xa.dtype.kind != 'f':
        d = np.max(np.abs(xa.astype(float) - ya.astype(float)))
        return '%s(max diff %.3e)' % (v, d)
    nx, ny = np.isnan(xa), np.isnan(ya)
    nan_mismatch = int(np.count_nonzero(nx != ny))
    neq = ~nx & ~ny & (xa != ya)
    parts = []
    if neq.any():
        with np.errstate(invalid='ignore', over='ignore'):
            d = np.max(np.abs(xa[neq].astype(float) - ya[neq].astype(float)))
        parts.append('max diff %.3e' % d)
    if nan_mismatch:
        parts.append('NaN in one file only: %d' % nan_mismatch)
    if not parts:
        parts.append('bits differ, values equal')  # signed zeros or NaN payloads
    return '%s(%s)' % (v, ', '.join(parts))


def parse(argv):
    pos, opts, i = [], {'last': False, 'strict': False, 'json': None}, 0
    while i < len(argv):
        a = argv[i]
        if a == '--last':
            opts['last'] = True
        elif a == '--strict':
            opts['strict'] = True
        elif a == '--json':
            if i + 1 >= len(argv):
                raise ValueError('--json needs a file name')
            opts['json'] = argv[i + 1]; i += 1
        elif a.startswith('--'):
            raise ValueError('unknown option ' + a)
        else:
            pos.append(a)
        i += 1
    if len(pos) not in (2, 3):
        raise ValueError('need two files and an optional label')
    return pos, opts


def compare(pos, opts):
    last, strict = opts['last'], opts['strict']
    A, B = nc.Dataset(pos[0]), nc.Dataset(pos[1])
    A.set_auto_maskandscale(False)
    B.set_auto_maskandscale(False)
    label = pos[2] if len(pos) > 2 else ''
    ta, tb = record_dim(A), record_dim(B)
    na = len(A.dimensions[ta]) if ta else 0
    nb = len(B.dimensions[tb]) if tb else 0
    if last and (na == 0 or nb == 0):
        raise ValueError('--last needs at least one record in each file')
    only_a = sorted(set(A.variables) - set(B.variables))
    only_b = sorted(set(B.variables) - set(A.variables))
    only = sorted(only_a + only_b)
    bad, n, status = [], 0, {}
    if strict:
        for v in only_a:
            bad.append('%s(only in A)' % v); status[v] = 'only in A'
        for v in only_b:
            bad.append('%s(only in B)' % v); status[v] = 'only in B'
    for v in sorted(set(A.variables) & set(B.variables)):
        x, y = A[v], B[v]
        k = len(bad)
        if strict and x.dimensions != y.dimensions:
            bad.append('%s(dimensions %s vs %s)' % (v, ','.join(x.dimensions), ','.join(y.dimensions)))
        rec = x.ndim > 0 and ta is not None and x.dimensions[0] == ta
        rec_b = y.ndim > 0 and tb is not None and y.dimensions[0] == tb
        if rec != rec_b:
            bad.append('%s(record dimension in one file only)' % v)
            status[v] = '; '.join(bad[k:]); continue
        if rec:
            if last:
                xa, ya = np.asarray(x[na - 1]), np.asarray(y[nb - 1])
            else:
                if na != nb:
                    bad.append('%s(records %d vs %d)' % (v, na, nb))
                    status[v] = '; '.join(bad[k:]); continue
                xa, ya = np.asarray(x[:]), np.asarray(y[:])
        else:
            xa, ya = np.asarray(x[:]), np.asarray(y[:])
        # compare values, not file byte order
        xa = xa.astype(xa.dtype.newbyteorder('='), copy=False)
        ya = ya.astype(ya.dtype.newbyteorder('='), copy=False)
        n += 1
        if xa.shape != ya.shape:
            bad.append('%s(shape)' % v)
        elif xa.dtype != ya.dtype:
            bad.append('%s(type %s vs %s)' % (v, xa.dtype, ya.dtype))
        else:
            if xa.dtype.kind == 'O':
                same = all(p == q for p, q in zip(xa.ravel(), ya.ravel()))
            else:
                same = xa.tobytes() == ya.tobytes()
            if not same:
                bad.append(describe(v, xa, ya))
        status[v] = '; '.join(bad[k:]) if len(bad) > k else 'bit-identical'
    print('%s %s: %d variables, records %d vs %d%s, only in one file: %s' % (
        label, 'last record' if last else 'all records', n, na, nb, '', ', '.join(only) if only else 'none'))
    print('  RESULT:', 'bit-identical' if not bad else 'DIFFER: ' + ' '.join(bad[:12]))
    result = {
        'files': pos[:2], 'label': label, 'mode': 'last record' if last else 'all records',
        'strict': strict, 'records': [na, nb], 'record_dims': [ta, tb],
        'variables_compared': n, 'only_in_A': only_a, 'only_in_B': only_b,
        'result': 'bit-identical' if not bad else 'differ', 'differences': bad,
        'variables': status,
    }
    if opts['json']:
        with open(opts['json'], 'x') as fh:
            json.dump(result, fh, indent=1)
    return 0 if not bad else 1


if __name__ == '__main__':
    try:
        pos, opts = parse(sys.argv[1:])
        code = compare(pos, opts)
    except Exception as exc:  # usage, I/O and file-structure errors
        print('cmp_nc.py: error: %s' % exc, file=sys.stderr)
        code = 2
    sys.exit(code)
