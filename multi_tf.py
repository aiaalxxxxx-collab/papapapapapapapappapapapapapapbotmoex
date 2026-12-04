# -*- coding: utf-8 -*-
"""
Мультитаймфреймовый движок для любой базы (_1m или _10m).

Отличие от ensemble.py: корзины строятся по floor метки времени, а не
слепым reshape. Слепой reshape склеивал вечер одного дня с утром другого
через ночной разрыв — «часовой» бар мог покрывать 16 часов. Здесь этого нет.

Каждый тикер укрупняется по СВОИМ барам, выравнивание — уже на целевом ТФ.
Пропуски остаются NaN, движок их пропускает.
"""
import os
import numpy as np
import pandas as pd

COMMISSION = 0.0004
UNIVERSE = ['SBER', 'GAZP', 'LKOH', 'GMKN', 'NVTK', 'MAGN', 'NLMK', 'CHMF',
            'TATN', 'PLZL', 'MOEX', 'SNGS', 'VTBR', 'MGNT']


class Base:
    """Набор тикеров на базовом таймфрейме."""

    def __init__(self, suffix, base_min, data='data', universe=None):
        self.base_min = base_min
        self.raw = {}
        for tk in (universe or UNIVERSE):
            f = os.path.join(data, f'{tk}{suffix}.csv')
            if not os.path.exists(f):
                continue
            d = pd.read_csv(f, usecols=lambda c: c in ('datetime', 'time', 'begin',
                                                       'open', 'close'))
            tc = next(c for c in ('datetime', 'time', 'begin') if c in d.columns)
            d[tc] = pd.to_datetime(d[tc])
            d = d.drop_duplicates(tc).set_index(tc).sort_index()
            d = d[(d['open'] > 0) & (d['close'] > 0)][['open', 'close']]
            self.raw[tk] = d
        if not self.raw:
            raise SystemExit(f'нет файлов *{suffix}.csv')
        self.tks = list(self.raw.keys())
        lo = max(d.index[0] for d in self.raw.values())
        hi = min(d.index[-1] for d in self.raw.values())
        for tk in self.tks:
            d = self.raw[tk]
            self.raw[tk] = d[(d.index >= lo) & (d.index <= hi)]
        self.lo, self.hi = lo, hi
        self._cache = {}

    def aggregate(self, minutes):
        if minutes in self._cache:
            return self._cache[minutes]
        if minutes % self.base_min:
            raise ValueError(f'{minutes}m не кратно базе {self.base_min}m')
        per = {}
        for tk in self.tks:
            d = self.raw[tk]
            key = d.index.floor(f'{minutes}min') if minutes > self.base_min else d.index
            g = d.groupby(key)
            per[tk] = pd.DataFrame({'o': g['open'].first(), 'c': g['close'].last()})
        idx = None
        for tk in self.tks:
            idx = per[tk].index if idx is None else idx.union(per[tk].index)
        idx = idx.sort_values()
        O = np.column_stack([per[tk]['o'].reindex(idx).values for tk in self.tks])
        C = np.column_stack([per[tk]['c'].reindex(idx).values for tk in self.tks])
        self._cache[minutes] = (pd.Series(idx), O, C)
        return self._cache[minutes]


def indicators(C, z_win=120, rsi_win=84):
    lc = np.log(np.where(C > 1e-9, C, np.nan))
    r = np.vstack([np.full((1, C.shape[1]), np.nan), np.diff(lc, axis=0)])
    sd = pd.DataFrame(r).rolling(z_win).std().shift(1).values
    z = r / np.where(sd > 1e-12, sd, np.nan)
    d = pd.DataFrame(C).diff()
    gain = d.where(d > 0, 0).rolling(rsi_win).mean()
    loss = (-d.where(d < 0, 0)).rolling(rsi_win).mean()
    rsi = (100 - 100 / (1 + gain / loss.replace(0, 1e-9))).shift(1).values
    return z, rsi, sd


class TF:
    def __init__(self, base, minutes, z_th=2.0, rsi_lo=35.0, rsi_hi=65.0, hold=12,
                 z_win=120, rsi_win=84):
        self.base = base
        self.k = minutes
        self.name = f'{minutes}m' if minutes < 60 else (
            f'{minutes // 60}h' if minutes % 60 == 0 else f'{minutes}m')
        self.z_th, self.rsi_lo, self.rsi_hi, self.hold = z_th, rsi_lo, rsi_hi, hold
        self.TIME, self.O, self.C = base.aggregate(minutes)
        self.z, self.rsi, self.sd = indicators(self.C, z_win, rsi_win)
        self.n = len(self.TIME)
        self.tks = base.tks

    def bar_at(self, ts):
        return int(np.searchsorted(self.TIME.values, np.datetime64(ts), side='right')) - 1

    def vol_p(self, a, b, p=40.0):
        v = self.sd[a:b].ravel()
        v = v[np.isfinite(v)]
        return float(np.percentile(v, p)) if len(v) else 0.0

    def run(self, start, end, risk, lev, max_pos, min_vol, eq0=10000.0, hold=None):
        O, C, z, rsi, sd = self.O, self.C, self.z, self.rsi, self.sd
        zl, zs, rl, rh = -self.z_th, self.z_th, self.rsi_lo, self.rsi_hi
        hold = self.hold if hold is None else hold
        equity = peak = eq0
        eq_curve = [equity]
        trades, positions = [], []

        for i in range(start, end):
            keep = []
            for p in positions:
                if i >= p['x']:
                    xp = C[i, p['tk']]
                    if np.isfinite(xp) and xp > 0:
                        ret = (xp - p['e']) / p['e'] if p['s'] == 'L' else (p['e'] - xp) / p['e']
                        fee = p['sz'] * p['lv'] * COMMISSION * 2.0
                        pnl = p['sz'] * ret * p['lv'] - fee
                        equity += pnl
                        trades.append({'s': p['s'], 'ret': ret, 'pnl': pnl,
                                       'net': pnl / p['sz'] if p['sz'] > 0 else 0.0,
                                       'bar': i, 'tk': self.tks[p['tk']], 'tf': self.name})
                else:
                    keep.append(p)
            positions = keep

            eq_curve.append(equity)
            peak = max(peak, equity)
            if equity <= eq0 * 0.01:
                break
            if i >= end - hold - 1:
                continue

            vok = np.isfinite(sd[i]) & (sd[i] >= min_vol)
            lo = (z[i] < zl) & np.isfinite(z[i]) & (rsi[i] < rl) & np.isfinite(rsi[i]) & vok
            so = (z[i] > zs) & np.isfinite(z[i]) & (rsi[i] > rh) & np.isfinite(rsi[i]) & vok
            cands = [('L', j, abs(z[i, j])) for j in np.where(lo)[0]] + \
                    [('S', j, abs(z[i, j])) for j in np.where(so)[0]]
            if not cands:
                continue
            free = max_pos - len(positions)
            if free <= 0:
                continue
            cands.sort(key=lambda x: x[2], reverse=True)
            sel = cands[:free]

            dd = 1 - equity / peak if peak > 0 else 0.0
            cr = min(risk * max(0.4, 1 - dd * 1.5), risk * 1.2)
            cl = lev * max(0.6, 1 - dd)
            for s, j, _ in sel:
                e = O[i + 1, j]
                if not np.isfinite(e) or e <= 0:
                    continue
                positions.append({'s': s, 'tk': j, 'e': e, 'x': i + 1 + hold,
                                  'sz': equity * cr / len(sel), 'lv': cl})

        eq = np.array(eq_curve)
        idx = pd.to_datetime(self.TIME.iloc[start:start + len(eq)].values)
        return {'equity': eq, 'trades': trades, 'tf': self.name,
                'series': pd.Series(eq[:len(idx)], index=idx)}


def stats(series, label=''):
    eq = series.values.astype(float)
    yrs = (series.index[-1] - series.index[0]).days / 365.25
    tot = eq[-1] / eq[0] - 1
    cagr = (1 + tot) ** (1 / yrs) - 1 if tot > -1 and yrs > 0 else -1.0
    dd = float((1 - eq / np.maximum.accumulate(eq)).max())
    d = series.resample('D').last().dropna()
    rr = d.pct_change().dropna().values
    rr = rr[np.isfinite(rr)]
    sh = float(rr.mean() / rr.std() * np.sqrt(252)) if len(rr) > 2 and rr.std() > 1e-12 else 0.0
    yr, prev = {}, eq[0]
    for y, g in d.groupby(d.index.year):
        yr[int(y)] = float(g.iloc[-1] / prev - 1)
        prev = g.iloc[-1]
    roll = (d / d.shift(freq=pd.Timedelta(days=365)) - 1).dropna()
    return dict(label=label, total=tot, cagr=cagr, dd=dd, sharpe=sh, years=yrs,
                yearly=yr, final=float(eq[-1]),
                roll_min=float(roll.min()) if len(roll) else np.nan,
                roll_med=float(roll.median()) if len(roll) else np.nan,
                roll_pos=float((roll > 0).mean()) if len(roll) else np.nan)


def combine(runs, weights=None, eq0=10000.0):
    if weights is None:
        weights = [1.0 / len(runs)] * len(runs)
    grid = None
    for r in runs:
        d = r['series'].resample('D').last()
        grid = d.index if grid is None else grid.union(d.index)
    tot = None
    for r, w in zip(runs, weights):
        d = r['series'].resample('D').last().reindex(grid).ffill()
        if d.notna().any():
            d = d.fillna(d.dropna().iloc[0])
        leg = d / d.dropna().iloc[0] * (eq0 * w)
        tot = leg if tot is None else tot + leg
    return tot.dropna()
