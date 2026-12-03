package io.github.danielbolivar.decider

import java.text.Normalizer

/** Unigram tokenizer with the pruned es+en vocabulary. Same spec as decider/tokenizer.py. */
class Tokenizer(pieces: List<Pair<String, Float>>, val unkId: Int, val specials: Map<String, Int>) {
    private val index = HashMap<String, Int>(pieces.size * 2)
    private val score = FloatArray(pieces.size)
    private val maxLen: Int
    private val unkScore: Float
    private val cache = object : LinkedHashMap<String, IntArray>(4096, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, IntArray>?) = size > 50_000
    }

    init {
        var ml = 1
        var mn = 0f
        pieces.forEachIndexed { i, (p, s) ->
            index[p] = i; score[i] = s
            if (p.length > ml) ml = p.length
            if (s < mn) mn = s
        }
        maxLen = ml
        unkScore = mn - 10f
    }

    /** Returns token ids and, per token, [start, end) char offsets into [normalize] of the text. */
    fun encode(text: String, limit: Int = Int.MAX_VALUE): Pair<IntArray, Array<IntArray>> {
        val t = normalize(text)
        val ids = ArrayList<Int>()
        val offs = ArrayList<IntArray>()
        var start = 0
        while (start < t.length) {
            var end = t.indexOf(' ', start)
            if (end < 0) end = t.length
            val seg = segment(SPACE + t.substring(start, end))
            var c = start - 1
            var i = 0
            while (i < seg.size) {
                val pid = seg[i]; val ln = seg[i + 1]
                ids.add(pid); offs.add(intArrayOf(maxOf(c, start), c + ln))
                c += ln
                if (ids.size >= limit) return ids.toIntArray() to offs.toTypedArray()
                i += 2
            }
            start = end + 1
        }
        return ids.toIntArray() to offs.toTypedArray()
    }

    /** Viterbi over one metaspace word. Returns (id, charLen) pairs flattened. */
    private fun segment(w: String): IntArray {
        cache[w]?.let { return it }
        val n = w.length
        val best = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
        val backI = IntArray(n + 1) { -1 }
        val backP = IntArray(n + 1) { -1 }
        best[0] = 0f
        for (i in 0 until n) {
            if (best[i] == Float.NEGATIVE_INFINITY) continue
            val cl = if (Character.isHighSurrogate(w[i]) && i + 1 < n) 2 else 1
            var hit = false
            val top = minOf(n, i + maxLen)
            for (j in i + 1..top) {
                val pid = index[w.substring(i, j)] ?: continue
                if (j == i + cl) hit = true
                val s = best[i] + score[pid]
                if (s > best[j]) { best[j] = s; backI[j] = i; backP[j] = pid }
            }
            if (!hit) {
                val s = best[i] + unkScore
                if (s > best[i + cl]) { best[i + cl] = s; backI[i + cl] = i; backP[i + cl] = unkId }
            }
        }
        val out = ArrayList<Int>()
        var j = n
        while (j > 0) { val i = backI[j]; out.add(j - i); out.add(backP[j]); j = i }
        out.reverse()
        val r = out.toIntArray()
        cache[w] = r
        return r
    }

    companion object {
        const val SPACE = "▁"

        /** NFKC, every whitespace run to one space, trimmed (Python's str.split() semantics). */
        fun normalize(text: String): String {
            val t = Normalizer.normalize(text, Normalizer.Form.NFKC)
            val sb = StringBuilder(t.length)
            var space = false
            for (ch in t) {
                if (isPySpace(ch)) { space = true; continue }
                if (space && sb.isNotEmpty()) sb.append(' ')
                space = false
                sb.append(ch)
            }
            return sb.toString()
        }

        private fun isPySpace(c: Char): Boolean =
            c == ' ' || c in '\t'..'\r' || c in '\u001c'..'\u001f' || c == '\u0085' || c == ' ' ||
                c == ' ' || c in ' '..' ' || c == ' ' || c == ' ' || c == ' ' ||
                c == ' ' || c == '　'
    }
}
