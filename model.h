#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace tiny {
#ifdef CHECK_GRAD
using Real = double;
#else
using Real = float;
#endif
constexpr int N = 16, D = 16, Heads = 2, K = D / Heads, F = 32, V = 27, Start = V;
constexpr int Count = (V + 1) * D + 2 * N * D + 12 * D * D + 4 * D * F + 14 * D + D * V;
static_assert(D % Heads == 0, "head size");
inline int token(char c) { return c == ' ' ? 0 : c - 'a' + 1; }
inline char symbol(int id) { return id ? char('a' + id - 1) : ' '; }
struct Random {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    Real unit() { return (next() >> 8) * Real(1.0 / 16777216); }
};
struct Params {
    Real w[Count], g[Count], m[Count], v[Count];
    int used;
    Random rng;
    Real b1, b2;
    int alloc(int size, Real scale, Real center = 0) {
        int offset = used;
        if (size > Count - used)
            __builtin_trap();
        for (int i = 0; i < size; i++)
            w[used++] = center + scale * (2 * rng.unit() - 1);
        return offset;
    }
    void update(Real rate) {
        Real norm2 = 0;
        for (Real x : g)
            norm2 += x * x;
        Real clip = norm2 > 1 ? 1 / sqrt(norm2) : 1;
        b1 *= Real(.9);
        b2 *= Real(.999);
        for (int i = 0; i < Count; i++) {
            Real z = g[i] * clip;
            m[i] = Real(.9) * m[i] + Real(.1) * z;
            v[i] = Real(.999) * v[i] + Real(.001) * z * z;
            w[i] -= rate * (m[i] / (1 - b1)) / (sqrt(v[i] / (1 - b2)) + Real(1e-8));
        }
    }
};
// Each row represents one position. dx accumulates contributions from every path.
template <int C = D> struct Rows {
    Real x[N][C], dx[N][C];
    void clear() { memset(dx, 0, sizeof dx); }
};
using State = Rows<D>;
template <int A, int B> struct Linear {
    int base;
    void init(Params &p) { base = p.alloc(A * B, sqrt(Real(6) / (A + B))); }
    void run(Params &p, Rows<A> &a, Rows<B> &b, bool back) {
        for (int t = 0; t < N; t++) {
            if (!back)
                memset(b.x[t], 0, sizeof b.x[t]);
            for (int i = 0; i < A; i++) {
                int r = base + i * B;
                if (!back) {
                    for (int j = 0; j < B; j++)
                        b.x[t][j] += a.x[t][i] * p.w[r + j];
                } else {
                    for (int j = 0; j < B; j++) {
                        p.g[r + j] += a.x[t][i] * b.dx[t][j];
                        a.dx[t][i] += p.w[r + j] * b.dx[t][j];
                    }
                }
            }
        }
    }
};
struct Norm {
    int gain, bias;
    Real inv[N], z[N][D];
    void init(Params &p) {
        gain = p.alloc(D, 0, 1);
        bias = p.alloc(D, 0);
    }
    void run(Params &p, State &a, State &b, bool back) {
        for (int t = 0; t < N; t++) {
            Real s = 0, r = 0;
            if (!back) {
                for (Real x : a.x[t])
                    s += x;
                s /= D;
                for (Real x : a.x[t])
                    r += (x - s) * (x - s);
                inv[t] = 1 / sqrt(r / D + Real(1e-5));
                for (int i = 0; i < D; i++) {
                    z[t][i] = (a.x[t][i] - s) * inv[t];
                    b.x[t][i] = z[t][i] * p.w[gain + i] + p.w[bias + i];
                }
            } else {
                Real dz[D];
                for (int i = 0; i < D; i++) {
                    Real dy = b.dx[t][i];
                    p.g[gain + i] += dy * z[t][i];
                    p.g[bias + i] += dy;
                    dz[i] = dy * p.w[gain + i];
                    s += dz[i];
                    r += dz[i] * z[t][i];
                }
                for (int i = 0; i < D; i++)
                    a.dx[t][i] += inv[t] * (dz[i] - (s + z[t][i] * r) / D);
            }
        }
    }
};
inline Real softmax(Real *a, int n) {
    Real mx = a[0], sum = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > mx)
            mx = a[i];
    for (int i = 0; i < n; i++) {
        a[i] = exp(a[i] - mx);
        sum += a[i];
    }
    for (int i = 0; i < n; i++)
        a[i] /= sum;
    return mx + log(sum);
}
inline void skip(State &a, State &b, bool back) {
    for (int t = 0; t < N; t++)
        for (int i = 0; i < D; i++) {
            if (back)
                a.dx[t][i] += b.dx[t][i];
            else
                b.x[t][i] += a.x[t][i];
        }
}
// Pre-normalized residual attention. A null memory means self-attention.
struct Attention {
    Norm norm;
    Linear<D, D> query, key, value, output;
    State u, q, k, v, context;
    Real weights[Heads][N][N];
    void init(Params &p) {
        norm.init(p);
        query.init(p);
        key.init(p);
        value.init(p);
        output.init(p);
    }
    void run(Params &p, State &a, State *memory, State &b, bool causal, bool back) {
        State &source = memory ? *memory : u;
        if (!back) {
            b.clear();
            u.clear();
            q.clear();
            k.clear();
            v.clear();
            context.clear();
            norm.run(p, a, u, false);
            query.run(p, u, q, false);
            key.run(p, source, k, false);
            value.run(p, source, v, false);
        } else {
            skip(a, b, true);
            output.run(p, context, b, true);
        }
        const Real scale = 1 / sqrt(Real(K));
        for (int h = 0; h < Heads; h++)
            for (int t = 0; t < N; t++) {
                int start = h * K, end = start + K, n = causal ? t + 1 : N;
                Real *w = weights[h][t];
                if (!back) {
                    for (int j = 0; j < n; j++) {
                        Real score = 0;
                        for (int i = start; i < end; i++)
                            score += q.x[t][i] * k.x[j][i];
                        w[j] = score * scale;
                    }
                    softmax(w, n);
                    for (int i = start; i < end; i++) {
                        Real s = 0;
                        for (int j = 0; j < n; j++)
                            s += w[j] * v.x[j][i];
                        context.x[t][i] = s;
                    }
                } else {
                    Real dw[N], dot = 0;
                    for (int j = 0; j < n; j++) {
                        dw[j] = 0;
                        for (int i = start; i < end; i++) {
                            dw[j] += context.dx[t][i] * v.x[j][i];
                            v.dx[j][i] += w[j] * context.dx[t][i];
                        }
                        dot += w[j] * dw[j];
                    }
                    // Softmax Jacobian times the incoming gradient, then score scaling.
                    for (int j = 0; j < n; j++) {
                        Real ds = w[j] * (dw[j] - dot) * scale;
                        for (int i = start; i < end; i++) {
                            q.dx[t][i] += ds * k.x[j][i];
                            k.dx[j][i] += ds * q.x[t][i];
                        }
                    }
                }
            }
        if (!back) {
            output.run(p, context, b, false);
            skip(a, b, false);
        } else {
            value.run(p, source, v, true);
            key.run(p, source, k, true);
            query.run(p, u, q, true);
            norm.run(p, a, u, true);
        }
    }
};
struct Feed {
    Norm norm;
    State u;
    Rows<F> hidden;
    Linear<D, F> up;
    Linear<F, D> down;
    void init(Params &p) {
        norm.init(p);
        up.init(p);
        down.init(p);
    }
    void run(Params &p, State &a, State &b, bool back) {
        if (!back) {
            b.clear();
            u.clear();
            hidden.clear();
            norm.run(p, a, u, false);
            up.run(p, u, hidden, false);
            for (auto &row : hidden.x)
                for (Real &x : row)
                    if (x < 0)
                        x = 0;
            down.run(p, hidden, b, false);
            skip(a, b, false);
        } else {
            skip(a, b, true);
            down.run(p, hidden, b, true);
            for (int t = 0; t < N; t++)
                for (int i = 0; i < F; i++)
                    if (hidden.x[t][i] <= 0)
                        hidden.dx[t][i] = 0;
            up.run(p, u, hidden, true);
            norm.run(p, a, u, true);
        }
    }
};
struct Model {
    Params p;
    int embedding, srcPos, dstPos;
    Attention encoder, decoder, cross;
    Feed encFeed, decFeed;
    Norm encNorm, decNorm;
    Linear<D, V> head;
    State src, e1, e2, memory, dst, d1, d2, d3, finalState;
    Rows<V> probs;
    void init(uint32_t seed = 42) {
        memset(&p, 0, sizeof p);
        p.rng.state = seed ? seed : 1;
        p.b1 = p.b2 = 1;
        embedding = p.alloc((V + 1) * D, Real(.3));
        srcPos = p.alloc(N * D, Real(.08));
        dstPos = p.alloc(N * D, Real(.08));
        encoder.init(p);
        encFeed.init(p);
        encNorm.init(p);
        decoder.init(p);
        cross.init(p);
        decFeed.init(p);
        decNorm.init(p);
        head.init(p);
        if (p.used != Count)
            __builtin_trap();
    }
    void embed(State &a, int t, int id, int pos, bool back) {
        for (int i = 0; i < D; i++) {
            int l = embedding + id * D + i, r = pos + t * D + i;
            if (back) {
                p.g[l] += a.dx[t][i];
                p.g[r] += a.dx[t][i];
            } else
                a.x[t][i] = p.w[l] + p.w[r];
        }
    }
    void pass(const char *text, bool back) {
        if (!back) {
            src.clear();
            dst.clear();
            memory.clear();
            finalState.clear();
            for (int t = 0; t < N; t++) {
                embed(src, t, token(text[t]), srcPos, false);
                embed(dst, t, t ? token(text[N + t - 1]) : Start, dstPos, false);
            }
            encoder.run(p, src, nullptr, e1, false, false);
            encFeed.run(p, e1, e2, false);
            encNorm.run(p, e2, memory, false);
            decoder.run(p, dst, nullptr, d1, true, false);
            cross.run(p, d1, &memory, d2, false, false);
            decFeed.run(p, d2, d3, false);
            decNorm.run(p, d3, finalState, false);
            head.run(p, finalState, probs, false);
        } else {
            memset(p.g, 0, sizeof p.g);
            head.run(p, finalState, probs, true);
            decNorm.run(p, d3, finalState, true);
            decFeed.run(p, d2, d3, true);
            cross.run(p, d1, &memory, d2, false, true);
            decoder.run(p, dst, nullptr, d1, true, true);
            encNorm.run(p, e2, memory, true);
            encFeed.run(p, e1, e2, true);
            encoder.run(p, src, nullptr, e1, false, true);
            for (int t = 0; t < N; t++) {
                embed(src, t, token(text[t]), srcPos, true);
                embed(dst, t, t ? token(text[N + t - 1]) : Start, dstPos, true);
            }
        }
    }
    Real loss(const char *text, bool gradients = false) {
        pass(text, false);
        Real sum = 0;
        for (int t = 0; t < N; t++) {
            int y = token(text[N + t]);
            Real score = probs.x[t][y];
            sum += softmax(probs.x[t], V) - score;
            for (int i = 0; i < V; i++)
                probs.dx[t][i] = (probs.x[t][i] - (i == y)) / N;
        }
        if (gradients)
            pass(text, true);
        return sum / N;
    }
};
} // namespace tiny
