package com.ff.aimbot

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Path
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.Gravity
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.widget.TextView

class AimService : AccessibilityService() {

    companion object {
        @Volatile var instance: AimService? = null
        @Volatile var busy = false
        @Volatile var busySince = 0L
        @Volatile var showOverlay = true
    }

    @Volatile var gOk = 0
    @Volatile var gFail = 0
    @Volatile var gComp = 0
    @Volatile var gCanc = 0
    @Volatile var gLastMs = 0L
    @Volatile var gLastPx = 0f

    fun resumoGesto(): String {
        val dt = if (gLastMs == 0L) 0L else SystemClock.uptimeMillis() - gLastMs
        return "g ok=$gOk fal=$gFail comp=$gComp canc=$gCanc px=${gLastPx.toInt()} dt=$dt"
    }

    private val handler = Handler(Looper.getMainLooper())
    private var overlay: TextView? = null
    private var wm: WindowManager? = null
    private var lastUi = 0L

    override fun onServiceConnected() {
        instance = this
        criarOverlay()
    }

    private fun criarOverlay() {
        try {
            if (overlay != null) return
            val lp = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            )
            lp.gravity = Gravity.START or Gravity.TOP
            lp.x = 30
            lp.y = 10
            val tv = TextView(this)
            tv.setTextColor(Color.YELLOW)
            tv.setBackgroundColor(0xB0000000.toInt())
            tv.textSize = 10f
            tv.setPadding(12, 6, 12, 6)
            tv.text = "FF Aimbot debug\nparado"
            val w = getSystemService(WindowManager::class.java)
            w.addView(tv, lp)
            wm = w
            overlay = tv
        } catch (_: Exception) {
        }
    }

    fun setDebug(text: String) {
        if (!showOverlay) return
        val now = SystemClock.uptimeMillis()
        if (now - lastUi < 60) return
        lastUi = now
        handler.post {
            try {
                if (overlay == null) criarOverlay()
                overlay?.text = text
            } catch (_: Exception) {
            }
        }
    }

    private fun podeDisparar(): Boolean {
        if (!busy) return true
        if (SystemClock.uptimeMillis() - busySince > 400) {
            busy = false
            return true
        }
        return false
    }

    fun drag(x1: Float, y1: Float, x2: Float, y2: Float, msIn: Long) {
        val ms = if (msIn < 60L) 60L else msIn
        handler.post {
            if (!podeDisparar()) return@post
            busy = true
            busySince = SystemClock.uptimeMillis()
            gLastMs = busySince
            gLastPx = kotlin.math.hypot((x2 - x1).toDouble(), (y2 - y1).toDouble()).toFloat()
            val path = Path().apply {
                moveTo(x1, y1)
                lineTo((x1 + x2) / 2f, (y1 + y2) / 2f)
                lineTo(x2, y2)
            }
            val stroke = GestureDescription.StrokeDescription(path, 0L, ms)
            val g = GestureDescription.Builder().addStroke(stroke).build()
            val ok = dispatchGesture(g, object : GestureResultCallback() {
                override fun onCompleted(d: GestureDescription?) {
                    gComp++
                    busy = false
                }

                override fun onCancelled(d: GestureDescription?) {
                    gCanc++
                    busy = false
                }
            }, handler)
            if (ok) {
                gOk++
            } else {
                gFail++
                busy = false
            }
        }
    }

    fun tap(x: Float, y: Float) {
        handler.post {
            if (!podeDisparar()) return@post
            busy = true
            busySince = SystemClock.uptimeMillis()
            gLastMs = busySince
            val path = Path().apply {
                moveTo(x, y)
                lineTo(x + 1f, y)
            }
            val stroke = GestureDescription.StrokeDescription(path, 0L, 45L)
            val g = GestureDescription.Builder().addStroke(stroke).build()
            val ok = dispatchGesture(g, object : GestureResultCallback() {
                override fun onCompleted(d: GestureDescription?) {
                    gComp++
                    busy = false
                }

                override fun onCancelled(d: GestureDescription?) {
                    gCanc++
                    busy = false
                }
            }, handler)
            if (ok) {
                gOk++
            } else {
                gFail++
                busy = false
            }
        }
    }

    override fun onDestroy() {
        instance = null
        try {
            overlay?.let { wm?.removeView(it) }
        } catch (_: Exception) {
        }
        overlay = null
        super.onDestroy()
    }

    override fun onInterrupt() {}
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {}
}
