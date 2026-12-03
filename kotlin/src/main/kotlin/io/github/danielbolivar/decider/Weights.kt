package io.github.danielbolivar.decider

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A matrix kept quantized in memory: int8 values with a float scale per row or per 32-block. */
class QMatrix(val rows: Int, val cols: Int, val q: ByteArray, val scale: FloatArray, val block: Int) {
    /** y = W x (+ b). block == cols means one scale per row (int8); block == 32 means 4-bit blocks. */
    fun mul(x: FloatArray, xOff: Int, y: FloatArray, yOff: Int, bias: FloatArray?) {
        val nb = cols / block
        for (r in 0 until rows) {
            var acc = 0f
            val base = r * cols
            for (b in 0 until nb) {
                var s = 0f
                val o = base + b * block
                val xo = xOff + b * block
                for (c in 0 until block) s += q[o + c] * x[xo + c]
                acc += s * scale[r * nb + b]
            }
            y[yOff + r] = acc + (bias?.get(r) ?: 0f)
        }
    }

    fun row(r: Int, out: FloatArray, off: Int = 0) {
        val nb = cols / block
        for (c in 0 until cols) out[off + c] = q[r * cols + c] * scale[r * nb + c / block]
    }
}

class Weights(val vectors: Map<String, FloatArray>, val matrices: Map<String, QMatrix>) {
    fun v(name: String) = vectors[name] ?: error("missing tensor $name")
    fun m(name: String) = matrices[name] ?: error("missing tensor $name")
    fun hasV(name: String) = vectors.containsKey(name)

    companion object {
        /** Reads tensors listed in meta.json from model.bin. Matrices stay int8 in memory. */
        fun read(tensors: List<TensorInfo>, bin: ByteArray): Weights {
            val bb = ByteBuffer.wrap(bin).order(ByteOrder.LITTLE_ENDIAN)
            val vec = HashMap<String, FloatArray>()
            val mat = HashMap<String, QMatrix>()
            for (t in tensors) {
                val n = t.shape.fold(1) { a, b -> a * b }
                when (t.kind) {
                    "f32" -> {
                        val a = FloatArray(n)
                        bb.position(t.data); bb.asFloatBuffer().get(a)
                        vec[t.name] = a  // vectors and tiny matrices stay float32, row-major
                    }
                    "i8" -> {
                        val q = bin.copyOfRange(t.data, t.data + n)
                        val s = FloatArray(t.shape[0])
                        bb.position(t.scale); bb.asFloatBuffer().get(s)
                        mat[t.name] = QMatrix(t.shape[0], t.shape[1], q, s, t.shape[1])
                    }
                    "q4" -> {
                        val rows = t.shape[0]; val cols = t.shape[1]
                        val q = ByteArray(n)
                        for (i in 0 until n / 2) {
                            val b = bin[t.data + i].toInt() and 0xFF
                            q[2 * i] = ((b and 0x0F) - 8).toByte()
                            q[2 * i + 1] = ((b shr 4) - 8).toByte()
                        }
                        val ns = n / 32
                        val s = FloatArray(ns)
                        bb.position(t.scale)
                        for (i in 0 until ns) s[i] = halfToFloat(bb.short)
                        mat[t.name] = QMatrix(rows, cols, q, s, 32)
                    }
                }
            }
            return Weights(vec, mat)
        }

        fun halfToFloat(h: Short): Float {
            val bits = h.toInt() and 0xFFFF
            val sign = bits ushr 15
            val exp = (bits ushr 10) and 0x1F
            val mant = bits and 0x3FF
            val v = when (exp) {
                0 -> mant / 1024f * Math.pow(2.0, -14.0).toFloat()
                31 -> if (mant == 0) Float.POSITIVE_INFINITY else Float.NaN
                else -> (1 + mant / 1024f) * Math.pow(2.0, (exp - 15).toDouble()).toFloat()
            }
            return if (sign == 1) -v else v
        }
    }
}

data class TensorInfo(val name: String, val shape: IntArray, val kind: String, val data: Int, val scale: Int)
