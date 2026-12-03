package io.github.danielbolivar.decider

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Compares the Kotlin engine with the NumPy engine's outputs (dist/conformance.json). */
class ConformanceTest {
    private val dir = File(System.getProperty("decider.model"))
    private val cases = File(System.getProperty("decider.cases"))

    @Test
    fun matchesNumpy() {
        if (!dir.exists() || !cases.exists()) { println("skip: no model at $dir"); return }
        val m = Decider.load(dir)
        val arr = JSONArray(cases.readText())
        var worst = 0.0
        for (i in 0 until arr.length()) {
            val c = arr.getJSONObject(i)
            val qs = c.getJSONArray("questions").let { a -> (0 until a.length()).map { j ->
                val q = a.getJSONObject(j)
                val o = q.optJSONArray("options")
                Question(q.getString("type"), q.getString("text"), if (o == null) emptyList() else (0 until o.length()).map { o.getString(it) })
            } }
            val ids = c.getJSONArray("state_ids")
            val (kIds, _) = m.tokenizer.encode(c.getString("state"))
            val got = m.answer(c.getString("state"), qs)
            val exp = c.getJSONArray("answers")
            for (j in qs.indices) {
                val e = exp.getJSONObject(j); val g = got.answers[j]
                when (qs[j].type) {
                    "noul" -> worst = maxOf(worst, abs(e.getDouble("p") - g.p))
                    "choice", "score" -> {
                        assertEquals(e.getInt("pick"), g.pick, "case $i q $j pick")
                        val p = e.getJSONArray("probs")
                        for (k in 0 until p.length()) worst = maxOf(worst, abs(p.getDouble(k) - g.probs[k]))
                    }
                    else -> {
                        assertEquals(e.getString("text"), g.text, "case $i q $j span")
                        worst = maxOf(worst, abs(e.getDouble("p_present") - g.pPresent))
                    }
                }
            }
            assertEquals((0 until ids.length()).map { ids.getInt(it) }, kIds.toList(), "case $i tokens")
        }
        println("cases ${arr.length()}, worst probability difference $worst")
        assertTrue(worst < 1e-3, "worst difference $worst")
    }
}
