package io.github.danielbolivar.decider

import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/** One question about a message. type is "noul", "choice", "score" or "span". */
data class Question(val type: String, val text: String, val options: List<String> = emptyList()) {
    companion object {
        fun noul(text: String) = Question("noul", text)
        fun choice(text: String, vararg options: String) = Question("choice", text, options.toList())
        fun score(text: String, vararg levels: String) = Question("score", text, levels.toList())
        fun span(text: String) = Question("span", text)
    }
}

/** p: probability (noul); probs/pick/confidence (choice, score); score in 0..1 (score); text/pPresent (span). */
data class Answer(
    val type: String,
    val p: Double = Double.NaN,
    val probs: DoubleArray = DoubleArray(0),
    val pick: Int = -1,
    val confidence: Double = Double.NaN,
    val score: Double = Double.NaN,
    val text: String = "",
    val pPresent: Double = Double.NaN,
)

data class Result(val answers: List<Answer>, val tokens: Int, val truncated: Boolean, val ms: Double)

/**
 * The decider-es-en engine. Pure Kotlin, no native code.
 *
 *     val m = Decider.load(File("decider-es-en"))
 *     val r = m.answer("recuérdame pagar el arriendo el viernes", listOf(Question.noul("The person wants a reminder.")))
 */
class Decider(meta: JSONObject, bin: ByteArray) {
    private val cfg = meta.getJSONObject("cfg")
    private val d = cfg.getInt("d")
    private val layers = cfg.getInt("layers")
    private val heads = cfg.getInt("heads")
    private val ff = cfg.getInt("ff")
    private val dh = cfg.getInt("dh_head")
    private val eps = cfg.getDouble("ln_eps").toFloat()
    private val fmt = meta.getJSONObject("format")
    private val tsMax = fmt.getInt("ts_max")
    private val pQ = fmt.getInt("p_q")
    private val qMax = fmt.getInt("q_max")
    private val kMax = fmt.getInt("k_max")
    private val spanMax = fmt.getInt("span_max")
    private val temp = meta.optJSONObject("temp") ?: JSONObject()
    val tokenizer: Tokenizer
    private val w: Weights

    init {
        val tk = meta.getJSONObject("tokenizer")
        val arr = tk.getJSONArray("pieces")
        val pieces = (0 until arr.length()).map { val e = arr.getJSONArray(it); e.getString(0) to e.getDouble(1).toFloat() }
        val sp = tk.getJSONObject("specials")
        tokenizer = Tokenizer(pieces, tk.getInt("unk_id"), sp.keys().asSequence().associateWith { sp.getInt(it) })
        val ts = meta.getJSONArray("tensors")
        val infos = (0 until ts.length()).map {
            val t = ts.getJSONObject(it)
            val sh = t.getJSONArray("shape")
            TensorInfo(t.getString("name"), IntArray(sh.length()) { i -> sh.getInt(i) }, t.getString("kind"),
                t.getInt("data"), t.optInt("scale", -1))
        }
        w = Weights.read(infos, bin)
    }

    private class Enc(val ids: IntArray, val pos: IntArray, val blk: IntArray, val stOff: Array<IntArray>,
                      val ans: IntArray, val opts: List<IntArray>, val types: List<String>, val truncated: Boolean)

    private fun encode(state: String, qs: List<Question>): Enc {
        val sp = tokenizer.specials
        val (stIds, stOff) = tokenizer.encode(state, tsMax)
        val n = minOf(stIds.size, tsMax - 1)
        val ids = ArrayList<Int>(); val pos = ArrayList<Int>(); val blk = ArrayList<Int>()
        ids.add(sp.getValue("<|state|>")); pos.add(0); blk.add(0)
        for (i in 0 until n) { ids.add(stIds[i]); pos.add(i + 1); blk.add(0) }
        val ans = IntArray(qs.size); val opts = ArrayList<IntArray>()
        qs.forEachIndexed { qi, q ->
            require(q.type in setOf("noul", "choice", "score", "span")) { "question ${qi + 1}: unknown type ${q.type}" }
            if (q.type == "choice" || q.type == "score") require(q.options.size in 2..kMax) { "question ${qi + 1}: needs 2 to $kMax options" }
            else require(q.options.isEmpty()) { "question ${qi + 1}: a ${q.type} question takes no options" }
            val b = ArrayList<Int>()
            b.add(sp.getValue("<|${q.type}|>")); b.addAll(tokenizer.encode(q.text).first.toList())
            val ol = ArrayList<Int>()
            if (q.options.isNotEmpty()) {
                b.add(sp.getValue("<|sep|>"))
                val mk = sp.getValue(if (q.type == "choice") "<|o|>" else "<|lv|>")
                for (o in q.options) { b.addAll(tokenizer.encode(o).first.toList()); ol.add(b.size); b.add(mk) }
            }
            val al = b.size
            b.add(sp.getValue("<|ans|>"))
            require(b.size <= qMax) { "question ${qi + 1}: too long (${b.size} tokens, max $qMax)" }
            val base = ids.size
            b.forEachIndexed { j, id -> ids.add(id); pos.add(pQ + j); blk.add(qi + 1) }
            ans[qi] = base + al
            opts.add(ol.map { base + it }.toIntArray())
        }
        return Enc(ids.toIntArray(), pos.toIntArray(), blk.toIntArray(), stOff.copyOf(n).requireNoNulls(), ans, opts,
            qs.map { it.type }, stIds.size > n)
    }

    private fun layerNorm(x: FloatArray, off: Int, g: FloatArray, b: FloatArray, e: Float) {
        var m = 0f
        for (i in 0 until d) m += x[off + i]
        m /= d
        var v = 0f
        for (i in 0 until d) { val t = x[off + i] - m; v += t * t }
        val inv = 1f / sqrt(v / d + e)
        for (i in 0 until d) x[off + i] = (x[off + i] - m) * inv * g[i] + b[i]
    }

    private fun hidden(e: Enc): FloatArray {
        val T = e.ids.size
        val x = FloatArray(T * d)
        val word = w.m("word.weight"); val pos = w.m("posemb.weight"); val t0 = w.v("type0")
        val tmp = FloatArray(d)
        for (t in 0 until T) {
            word.row(e.ids[t], x, t * d)
            pos.row(e.pos[t], tmp)
            for (i in 0 until d) x[t * d + i] += tmp[i] + t0[i]
            layerNorm(x, t * d, w.v("eln.weight"), w.v("eln.bias"), eps)
        }
        val q = FloatArray(T * d); val k = FloatArray(T * d); val v = FloatArray(T * d); val y = FloatArray(T * d)
        val o = FloatArray(T * d); val f = FloatArray(T * ff)
        val hd = d / heads
        val sc = 1f / sqrt(hd.toFloat())
        val s = FloatArray(T)
        for (l in 0 until layers) {
            val p = "blocks.$l."
            for (t in 0 until T) {
                w.m(p + "q.weight").mul(x, t * d, q, t * d, w.v(p + "q.bias"))
                w.m(p + "k.weight").mul(x, t * d, k, t * d, w.v(p + "k.bias"))
                w.m(p + "v.weight").mul(x, t * d, v, t * d, w.v(p + "v.bias"))
            }
            for (h in 0 until heads) {
                val ho = h * hd
                for (i in 0 until T) {
                    var mx = Float.NEGATIVE_INFINITY
                    for (j in 0 until T) {
                        if (e.blk[j] != 0 && e.blk[j] != e.blk[i]) { s[j] = Float.NEGATIVE_INFINITY; continue }
                        var a = 0f
                        for (c in 0 until hd) a += q[i * d + ho + c] * k[j * d + ho + c]
                        s[j] = a * sc
                        if (s[j] > mx) mx = s[j]
                    }
                    var z = 0f
                    for (j in 0 until T) { s[j] = if (s[j] == Float.NEGATIVE_INFINITY) 0f else exp(s[j] - mx); z += s[j] }
                    for (c in 0 until hd) {
                        var a = 0f
                        for (j in 0 until T) if (s[j] != 0f) a += s[j] * v[j * d + ho + c]
                        y[i * d + ho + c] = a / z
                    }
                }
            }
            for (t in 0 until T) {
                w.m(p + "o.weight").mul(y, t * d, o, t * d, w.v(p + "o.bias"))
                for (i in 0 until d) x[t * d + i] += o[t * d + i]
                layerNorm(x, t * d, w.v(p + "ln1.weight"), w.v(p + "ln1.bias"), eps)
                w.m(p + "fc.weight").mul(x, t * d, f, t * ff, w.v(p + "fc.bias"))
                for (i in 0 until ff) f[t * ff + i] = gelu(f[t * ff + i])
                w.m(p + "fc2.weight").mul(f, t * ff, o, t * d, w.v(p + "fc2.bias"))
                for (i in 0 until d) x[t * d + i] += o[t * d + i]
                layerNorm(x, t * d, w.v(p + "ln2.weight"), w.v(p + "ln2.bias"), eps)
            }
        }
        for (t in 0 until T) layerNorm(x, t * d, w.v("hnorm.weight"), w.v("hnorm.bias"), 1e-5f)
        return x
    }

    /** Projects hidden row h[off] with a float (rows x d) or quantized matrix. */
    private fun proj(name: String, h: FloatArray, off: Int): FloatArray {
        w.matrices[name]?.let { val out = FloatArray(it.rows); it.mul(h, off, out, 0, null); return out }
        val m = w.v(name)
        val rows = m.size / d
        return FloatArray(rows) { r -> var a = 0f; for (c in 0 until d) a += m[r * d + c] * h[off + c]; a }
    }

    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    private fun softmax(z: DoubleArray): DoubleArray {
        val m = z.max(); val e = z.map { exp(it - m) }; val s = e.sum(); return e.map { it / s }.toDoubleArray()
    }

    fun answer(state: String, questions: List<Question>): Result {
        val t0 = System.nanoTime()
        val e = encode(state, questions)
        val h = hidden(e)
        val S = e.stOff.size
        val norm = Tokenizer.normalize(state)
        val sq = sqrt(dh.toDouble())
        val out = questions.indices.map { qi ->
            val a = e.ans[qi] * d
            when (val type = e.types[qi]) {
                "noul" -> {
                    val z = (dot(w.v("noul.weight"), h.copyOfRange(a, a + d)) + w.v("noul.bias")[0]) / temp.optDouble("noul", 1.0)
                    Answer(type, p = 1 / (1 + exp(-z)))
                }
                "choice", "score" -> {
                    val sel = if (type == "score") 1 else 0
                    val qa = proj("A.$sel.weight", h, a)
                    val sc = exp(w.v("scale")[sel].toDouble())
                    val z = DoubleArray(e.opts[qi].size) { i -> sc * dot(proj("O.$sel.weight", h, e.opts[qi][i] * d), qa) / sq / temp.optDouble(type, 1.0) }
                    val p = softmax(z)
                    val k = p.size
                    val ent = -p.sumOf { if (it > 0) it * ln(it) else 0.0 }
                    val pick = p.indices.maxBy { p[it] }
                    Answer(type, probs = p, pick = pick, confidence = 1 - ent / ln(k.toDouble()),
                        score = if (type == "score") p.indices.sumOf { p[it] * it / (k - 1).toDouble() } else Double.NaN)
                }
                else -> {
                    if (S == 0) return@map Answer(type, pPresent = 0.0)
                    val qs = proj("sq.weight", h, a)
                    val st = DoubleArray(S + 1)
                    st[0] = (dot(w.v("snull.weight"), h.copyOfRange(a, a + d)) + w.v("snull.bias")[0]).toDouble()
                    for (t in 0 until S) st[t + 1] = dot(proj("sk.weight", h, (t + 1) * d), qs) / sq
                    val ps = softmax(st.map { it / temp.optDouble("span", 1.0) }.toDoubleArray())
                    var b = 0
                    for (t in 1 until S) if (st[t + 1] > st[b + 1]) b = t
                    val eq = proj("eq.weight", h, a); val es = proj("es.weight", h, (b + 1) * d)
                    val qe = FloatArray(eq.size) { eq[it] + es[it] }
                    var be = b; var bv = Double.NEGATIVE_INFINITY
                    for (t in b until minOf(S, b + spanMax)) {
                        val v = dot(proj("ek.weight", h, (t + 1) * d), qe) / sq
                        if (v > bv) { bv = v; be = t }
                    }
                    Answer(type, pPresent = 1 - ps[0], text = norm.substring(e.stOff[b][0], e.stOff[be][1]).trim())
                }
            }
        }
        return Result(out, e.ids.size, e.truncated, (System.nanoTime() - t0) / 1e6)
    }

    companion object {
        fun load(dir: File) = Decider(JSONObject(File(dir, "meta.json").readText()), File(dir, "model.bin").readBytes())

        private fun gelu(x: Float): Float = 0.5f * x * (1f + erf(x / 1.4142135f))

        /** erf with |error| < 1.2e-7 (Numerical Recipes erfc Chebyshev). */
        private fun erf(x: Float): Float {
            val z = abs(x.toDouble())
            val t = 1.0 / (1.0 + 0.5 * z)
            val r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
                t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
                t * (-0.82215223 + t * 0.17087277)))))))))
            return (if (x >= 0) 1.0 - r else r - 1.0).toFloat()
        }
    }
}
