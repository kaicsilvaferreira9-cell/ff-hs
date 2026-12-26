package com.ff.aimbot

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Rect
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.view.WindowManager
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.hypot

class VisionService : Service() {

    companion object {
        const val ACTION_START = "start"
        const val ACTION_STOP = "stop"
        const val CHANNEL = "ffaim"
        const val NOTIF_ID = 42
        const val CAP_W = 960
        const val CONF = 0.20f
    }

    private var projection: MediaProjection? = null
    private var vd: VirtualDisplay? = null
    private var reader: ImageReader? = null
    private var interp: Interpreter? = null
    private var out: Array<Array<FloatArray>>? = null

    private var N = 320
    private var chan = 3
    private var nchw = false
    private var modoOut = 1
    private var nRows = 6
    private var nAnch = 2100

    private var px = IntArray(0)
    private var inBuf: ByteBuffer? = null
    private var fb: FloatBuffer? = null

    private var fullBmp: Bitmap? = null
    private var smallBmp: Bitmap? = null
    private var canvas: Canvas? = null
    private val paint = Paint().apply { isFilterBitmap = true }
    private val srcR = Rect()
    private val dstR = Rect()

    private var capW = CAP_W
    private var capH = 432
    private var realW = 2400
    private var realH = 1080

    private var lastMove = 0L
    private var lastTap = 0L
    private lateinit var prefs: SharedPreferences

    private var info = "modelo?"
    private var frames = 0
    private var lastShow = 0L

    private var aEst = 1.5f
    private var bEst = 1.5f
    private var prevEx = 0f
    private var prevEy = 0f
    private var prevSet = false
    private var lastDragX = 0f
    private var lastDragY = 0f
    private var lastDragT = 0L
    private var predEx = 0f
    private var predEy = 0f
    private var predT = 0L

    private val thread = HandlerThread("vision").apply { start() }
    private val worker = Handler(thread.looper)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        prefs = getSharedPreferences("cfg", Context.MODE_PRIVATE)
        try {
            loadModel()
            dbg("modelo ok")
        } catch (e: Exception) {
            info = "MODELO ERRO"
            dbg("${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun dbg(s: String) {
        AimService.instance?.setDebug("FF v7\n$info\n$s")
    }

    private fun loadModel() {
        val bytes = assets.open("best.tflite").use { it.readBytes() }
        val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        buf.put(bytes)
        buf.rewind()

        val itp = Interpreter(buf, Interpreter.Options().apply { setNumThreads(4) })
        interp = itp

        val ish = itp.getInputTensor(0).shape()
        nchw = false
        chan = 3
        N = 320
        if (ish.size == 4) {
            if (ish[1] == 3 && ish[2] == ish[3]) {
                nchw = true
                N = ish[2]
            } else if (ish[3] == 3) {
                nchw = false
                N = ish[1]
            } else {
                N = ish[1]
            }
        }
        if (N < 32) N = 320
        px = IntArray(N * N)
        inBuf = ByteBuffer.allocateDirect(N * N * chan * 4).order(ByteOrder.nativeOrder())
        fb = inBuf!!.asFloatBuffer()

        val s = itp.getOutputTensor(0).shape()
        out = Array(s[0]) { Array(s[1]) { FloatArray(s[2]) } }
        nRows = s[1]
        nAnch = s[2]

        modoOut = if (s[2] == 6 && s[1] > 12) 3 else 1

        info = "in=${ish.contentToString()} out=${s.contentToString()} nchw=$nchw N=$N"
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                parar()
                return START_NOT_STICKY
            }
            else -> iniciar(intent)
        }
        return START_STICKY
    }

    private fun canal() {
        val nm = getSystemService(NotificationManager::class.java)
        if (nm.getNotificationChannel(CHANNEL) == null) {
            nm.createNotificationChannel(
                NotificationChannel(CHANNEL, "FF Aimbot", NotificationManager.IMPORTANCE_LOW)
            )
        }
    }

    private fun iniciar(intent: Intent?) {
        canal()

        val nota = Notification.Builder(this, CHANNEL)
            .setContentTitle("FF Aimbot ativo")
            .setContentText("Mira automatica rodando")
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .build()

        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIF_ID, nota, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, nota)
        }

        val code = intent?.getIntExtra("code", 0) ?: 0
        @Suppress("DEPRECATION")
        val data = intent?.getParcelableExtra<Intent>("data")
        if (data == null) {
            dbg("SEM DATA (permissao negada?)")
            return
        }

        val dm = DisplayMetrics()
        @Suppress("DEPRECATION")
        (getSystemService(Context.WINDOW_SERVICE) as WindowManager)
            .defaultDisplay.getRealMetrics(dm)

        realW = maxOf(dm.widthPixels, dm.heightPixels)
        realH = minOf(dm.widthPixels, dm.heightPixels)

        val k = CAP_W / realW.toFloat()
        capW = CAP_W
        capH = (realH * k).toInt().coerceAtLeast(64)

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = mpm.getMediaProjection(code, data)

        val hMain = Handler(Looper.getMainLooper())
        projection!!.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                dbg("projecao parada")
                parar()
            }
        }, hMain)

        reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
        reader!!.setOnImageAvailableListener({ r ->
            val img = r.acquireLatestImage() ?: return@setOnImageAvailableListener
            worker.post { processar(img) }
        }, worker)

        vd = projection!!.createVirtualDisplay(
            "ffaim", capW, capH, dm.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            reader!!.surface, null, worker
        )

        dbg("init ok cap=${capW}x$capH real=${realW}x$realH")
    }

    private fun parar() {
        try {
            vd?.release()
        } catch (_: Exception) {
        }
        vd = null
        try {
            reader?.close()
        } catch (_: Exception) {
        }
        reader = null
        try {
            projection?.stop()
        } catch (_: Exception) {
        }
        projection = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        parar()
        interp?.close()
        interp = null
        try { fullBmp?.recycle() } catch (_: Exception) {}
        try { smallBmp?.recycle() } catch (_: Exception) {}
        thread.quitSafely()
        super.onDestroy()
    }

    private fun processar(img: Image) {
        try {
            frames++
            val plane = img.planes[0]
            val buffer = plane.buffer
            val rs = plane.rowStride
            val ps = plane.pixelStride
            val bw = rs / ps

            var fbmp = fullBmp
            if (fbmp == null || fbmp.width != bw || fbmp.height != capH) {
                try {
                    fbmp?.recycle()
                } catch (_: Exception) {
                }
                fbmp = Bitmap.createBitmap(bw, capH, Bitmap.Config.ARGB_8888)
                fullBmp = fbmp
            }
            buffer.rewind()
            fbmp.copyPixelsFromBuffer(buffer)
            img.close()

            var sbmp = smallBmp
            if (sbmp == null || sbmp.width != N) {
                sbmp = Bitmap.createBitmap(N, N, Bitmap.Config.ARGB_8888)
                smallBmp = sbmp
                canvas = Canvas(sbmp)
            }

            val fovFrac = prefs.getFloat("fov", 0.50f)
            var fov = (capH * fovFrac).toInt().coerceIn(64, minOf(capW, capH))
            var left = (capW - fov) / 2
            var top = (capH - fov) / 2
            if (left < 0 || top < 0 || left + fov > bw || top + fov > capH) {
                fov = minOf(bw, capH)
                left = (bw - fov) / 2
                top = (capH - fov) / 2
            }
            srcR.set(left, top, left + fov, top + fov)
            dstR.set(0, 0, N, N)
            canvas!!.drawBitmap(fbmp, srcR, dstR, paint)

            sbmp!!.getPixels(px, 0, N, 0, 0, N, N)

            var luma = 0L
            var cnt = 0
            var kk = 0
            while (kk < px.size) {
                val p = px[kk]
                luma += ((p shr 16) and 0xFF) + ((p shr 8) and 0xFF) + (p and 0xFF)
                cnt++
                kk += 499
            }
            val br = if (cnt > 0) (luma / (cnt * 3)).toInt() else -1

            val ib = inBuf!!
            val fbb = fb!!
            ib.rewind()
            fbb.rewind()
            if (nchw) {
                for (p in px) fbb.put(((p shr 16) and 0xFF) / 255f)
                for (p in px) fbb.put(((p shr 8) and 0xFF) / 255f)
                for (p in px) fbb.put((p and 0xFF) / 255f)
            } else {
                for (p in px) {
                    fbb.put(((p shr 16) and 0xFF) / 255f)
                    fbb.put(((p shr 8) and 0xFF) / 255f)
                    fbb.put((p and 0xFF) / 255f)
                }
            }
            ib.rewind()

            interp!!.run(ib, out)
            val o = out!!

            val headY = prefs.getFloat("heady", 0.10f)

            var detCount = 0
            var maxScore = 0f
            var maxCl0 = 0f
            var maxCl1 = 0f
            var coordMax = 0f

            if (modoOut == 3) {
                val n = o[0].size
                for (i in 0 until n) {
                    val r = o[0][i]
                    val c = r[4]
                    if (c <= 0.01f) continue
                    detCount++
                    if (c > maxScore) maxScore = c
                    if (c >= CONF) {
                        coordMax = maxOf(coordMax, abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3]))
                    }
                }
            } else {
                for (i in 0 until nAnch) {
                    var sc = 0f
                    for (cl in 4 until nRows) {
                        val v = o[0][cl][i]
                        if (v > sc) sc = v
                    }
                    if (nRows > 4) {
                        val v = o[0][4][i]
                        if (v > maxCl0) maxCl0 = v
                    }
                    if (nRows > 5) {
                        val v = o[0][5][i]
                        if (v > maxCl1) maxCl1 = v
                    }
                    if (sc <= 0.01f) continue
                    detCount++
                    if (sc > maxScore) maxScore = sc
                    if (sc >= CONF) {
                        coordMax = maxOf(
                            coordMax,
                            abs(o[0][0][i]), abs(o[0][1][i]), abs(o[0][2][i]), abs(o[0][3][i])
                        )
                    }
                }
            }

            val kc = if (coordMax > 0f && coordMax <= 1.6f) N.toFloat() else 1f

            var achou = false
            var melhorD = Float.MAX_VALUE
            var alvoX = 0f
            var alvoY = 0f

            fun avaliar(x1: Float, y1: Float, x2: Float, y2: Float) {
                val hx = (x1 + x2) / 2f
                val hy = y1 + (y2 - y1) * headY
                val dx = hx - N / 2f
                val dy = hy - N / 2f
                val d = dx * dx + dy * dy
                if (d < melhorD) {
                    melhorD = d
                    alvoX = dx
                    alvoY = dy
                    achou = true
                }
            }

            if (modoOut == 3) {
                val n = o[0].size
                for (i in 0 until n) {
                    val r = o[0][i]
                    if (r[4] < CONF) continue
                    avaliar(r[0] * kc, r[1] * kc, r[2] * kc, r[3] * kc)
                }
            } else {
                for (i in 0 until nAnch) {
                    var sc = 0f
                    for (cl in 4 until nRows) {
                        val v = o[0][cl][i]
                        if (v > sc) sc = v
                    }
                    if (sc < CONF) continue
                    val cx = o[0][0][i] * kc
                    val cy = o[0][1][i] * kc
                    val w = o[0][2][i] * kc
                    val h = o[0][3][i] * kc
                    avaliar(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f)
                }
            }

            val agora = SystemClock.uptimeMillis()

            if (agora - lastShow > 180) {
                lastShow = agora
                val g = AimService.instance?.resumoGesto() ?: "g null"
                val t = "m$modoOut f=$frames br=$br det=$detCount max=${(maxScore * 100).toInt()}% " +
                        "c0=${(maxCl0 * 100).toInt()} c1=${(maxCl1 * 100).toInt()} " +
                        (if (achou) "ach=1 d=${alvoX.toInt()},${alvoY.toInt()}" else "ach=0") +
                        " a=${(aEst * 100).toInt()}/${(bEst * 100).toInt()}" +
                        "\n$g"
                dbg(t)
            }

            val fator = (fov / N.toFloat()) * (realW / capW.toFloat())

            var ex = 0f
            var ey = 0f
            var temAlvo = false

            if (achou) {
                ex = alvoX * fator
                ey = alvoY * fator
                temAlvo = true

                val dtDrag = agora - lastDragT
                if (lastDragT > 0 && dtDrag in 1L..90L && prevSet) {
                    if (abs(lastDragX) > 2f) {
                        val a = -(ex - prevEx) / lastDragX
                        if (a > 0.05f && a < 30f) aEst = aEst * 0.7f + a * 0.3f
                    }
                    if (abs(lastDragY) > 2f) {
                        val ay = -(ey - prevEy) / lastDragY
                        if (ay > 0.05f && ay < 30f) bEst = bEst * 0.7f + ay * 0.3f
                    }
                }
                prevEx = ex
                prevEy = ey
                prevSet = true

                predEx = ex
                predEy = ey
                predT = agora
            } else {
                if (predT > 0 && agora - predT < 160) {
                    ex = predEx
                    ey = predEy
                    if (hypot(ex, ey) > 4f) temAlvo = true
                }
            }

            if (!temAlvo) return

            val dead = prefs.getFloat("dead", 8f)
            val dist = hypot(ex, ey)

            if (dist <= dead) {
                if (prefs.getBoolean("trig", false) && agora - lastTap > 140) {
                    lastTap = agora
                    val fx = prefs.getFloat("fx", 0.88f)
                    val fy = prefs.getFloat("fy", 0.74f)
                    AimService.instance?.tap(realW * fx, realH * fy)
                }
                return
            }

            val dur = prefs.getFloat("dur", 35f).toLong()
            if (agora - lastMove < (dur + 5).coerceAtLeast(30)) return

            val sens = prefs.getFloat("sens", 0.85f)
            val passo = prefs.getFloat("passo", 700f)

            var mx = ex * (sens / aEst.coerceIn(0.15f, 8f))
            var my = ey * (sens / bEst.coerceIn(0.15f, 8f))
            if (abs(mx) > passo) mx = if (mx > 0f) passo else -passo
            if (abs(my) > passo) my = if (my > 0f) passo else -passo
            if (abs(mx) + abs(my) < 0.8f) return

            lastMove = agora
            lastDragX = mx
            lastDragY = my
            lastDragT = agora

            predEx = ex - aEst * mx
            predEy = ey - bEst * my
            predT = agora

            val sx = realW * 0.50f
            val sy = realH * 0.50f
            AimService.instance?.drag(sx, sy, sx + mx, sy + my, dur)

        } catch (e: Exception) {
            try {
                img.close()
            } catch (_: Exception) {
            }
            dbg("ERRO ${e.javaClass.simpleName}: ${e.message}")
        }
    }
}
