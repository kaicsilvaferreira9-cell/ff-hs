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
import android.graphics.PixelFormat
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
        const val CONF = 0.40f
    }

    private var projection: MediaProjection? = null
    private var vd: VirtualDisplay? = null
    private var reader: ImageReader? = null
    private var interp: Interpreter? = null
    private var out: Array<Array<FloatArray>>? = null
    private var rawLayout = true

    private var N = 320
    private var px = IntArray(0)
    private var inBuf: ByteBuffer? = null
    private var fb: FloatBuffer? = null

    private var capW = CAP_W
    private var capH = 432
    private var realW = 2400
    private var realH = 1080

    private var lastMove = 0L
    private var lastTap = 0L
    private lateinit var prefs: SharedPreferences

    private val thread = HandlerThread("vision").apply { start() }
    private val worker = Handler(thread.looper)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        prefs = getSharedPreferences("cfg", Context.MODE_PRIVATE)
        loadModel()
    }

    private fun loadModel() {
        val bytes = assets.open("best.tflite").use { it.readBytes() }
        val buf = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
        buf.put(bytes)
        buf.rewind()

        val itp = Interpreter(buf, Interpreter.Options().apply { setNumThreads(4) })
        interp = itp

        val ish = itp.getInputTensor(0).shape()
        N = ish[1]
        px = IntArray(N * N)
        inBuf = ByteBuffer.allocateDirect(N * N * 3 * 4).order(ByteOrder.nativeOrder())
        fb = inBuf!!.asFloatBuffer()

        val s = itp.getOutputTensor(0).shape()
        out = Array(s[0]) { Array(s[1]) { FloatArray(s[2]) } }
        rawLayout = s[2] != 6
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> { parar(); return START_NOT_STICKY }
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
        val data = intent?.getParcelableExtra<Intent>("data") ?: return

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
            override fun onStop() { parar() }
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
    }

    private fun parar() {
        try { vd?.release() } catch (_: Exception) {}
        vd = null
        try { reader?.close() } catch (_: Exception) {}
        reader = null
        try { projection?.stop() } catch (_: Exception) {}
        projection = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        parar()
        interp?.close()
        interp = null
        thread.quitSafely()
        super.onDestroy()
    }

    private fun processar(img: Image) {
        try {
            val plane = img.planes[0]
            val buffer = plane.buffer
            val rs = plane.rowStride
            val ps = plane.pixelStride
            val bw = capW + (rs - ps * capW) / ps

            val full = Bitmap.createBitmap(bw, capH, Bitmap.Config.ARGB_8888)
            buffer.rewind()
            full.copyPixelsFromBuffer(buffer)
            img.close()

            val fovFrac = prefs.getFloat("fov", 0.50f)
            val fov = (capH * fovFrac).toInt().coerceIn(64, minOf(capW, capH))
            val left = (capW - fov) / 2
            val top = (capH - fov) / 2

            val crop = Bitmap.createBitmap(full, left, top, fov, fov)
            full.recycle()

            val small = Bitmap.createScaledBitmap(crop, N, N, true)
            crop.recycle()

            small.getPixels(px, 0, N, 0, 0, N, N)
            small.recycle()

            val ib = inBuf!!
            val fbb = fb!!
            ib.rewind()
            fbb.rewind()
            for (p in px) {
                fbb.put(((p shr 16) and 0xFF) / 255f)
                fbb.put(((p shr 8) and 0xFF) / 255f)
                fbb.put((p and 0xFF) / 255f)
            }
            ib.rewind()

            interp!!.run(ib, out)
            val o = out!!
            val headY = prefs.getFloat("heady", 0.10f)

            var maxv = 0f
            if (!rawLayout) {
                for (i in 0 until o[0].size) {
                    val r = o[0][i]
                    if (r[4] < CONF) continue
                    maxv = maxOf(maxv, r[0], r[1], r[2], r[3])
                }
            } else {
                if (o[0].isNotEmpty() && o[0][0].isNotEmpty()) {
                    val n = o[0][0].size
                    for (i in 0 until n) {
                        maxv = maxOf(maxv, o[0][0][i], o[0][1][i], o[0][2][i], o[0][3][i])
                    }
                }
            }
            val kc = if (maxv > 0f && maxv <= 1.6f) N.toFloat() else 1f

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

            if (!rawLayout) {
                for (i in 0 until o[0].size) {
                    val r = o[0][i]
                    if (r[4] < CONF) continue
                    avaliar(r[0] * kc, r[1] * kc, r[2] * kc, r[3] * kc)
                }
            } else {
                val n = o[0][0].size
                val nc = o[0].size - 4
                for (i in 0 until n) {
                    var sc = 0f
                    for (c in 0 until nc) {
                        val v = o[0][4 + c][i]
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

            if (!achou) return

            val fator = (fov / N.toFloat()) * (realW / capW.toFloat())
            val ex = alvoX * fator
            val ey = alvoY * fator

            val dead = prefs.getFloat("dead", 10f)
            val agora = SystemClock.uptimeMillis()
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

            if (agora - lastMove < 18) return
            lastMove = agora

            val sens = prefs.getFloat("sens", 0.60f)
            val passo = prefs.getFloat("passo", 420f)
            val dur = prefs.getFloat("dur", 25f).toLong()

            var mx = ex * sens
            var my = ey * sens
            if (abs(mx) > passo) mx = if (mx > 0f) passo else -passo
            if (abs(my) > passo) my = if (my > 0f) passo else -passo

            val sx = realW * 0.72f
            val sy = realH * 0.50f
            AimService.instance?.drag(sx, sy, sx + mx, sy + my, dur)

        } catch (e: Exception) {
            try { img.close() } catch (_: Exception) {}
        }
    }
}
