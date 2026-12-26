package com.ff.aimbot

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.os.Handler
import android.os.Looper
import android.view.accessibility.AccessibilityEvent

class AimService : AccessibilityService() {

    companion object {
        @Volatile var instance: AimService? = null
        @Volatile var busy = false
    }

    private val handler = Handler(Looper.getMainLooper())

    override fun onServiceConnected() { instance = this }
    override fun onDestroy() { instance = null; super.onDestroy() }
    override fun onInterrupt() {}
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {}

    fun drag(x1: Float, y1: Float, x2: Float, y2: Float, ms: Long) {
        handler.post {
            if (busy) return@post
            busy = true
            val path = Path().apply {
                moveTo(x1, y1)
                lineTo(x2, y2)
            }
            val stroke = GestureDescription.StrokeDescription(path, 0L, ms)
            val g = GestureDescription.Builder().addStroke(stroke).build()
            val ok = dispatchGesture(g, object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) { busy = false }
                override fun onCancelled(gestureDescription: GestureDescription?) { busy = false }
            }, handler)
            if (!ok) busy = false
        }
    }

    fun tap(x: Float, y: Float) {
        handler.post {
            if (busy) return@post
            busy = true
            val path = Path().apply {
                moveTo(x, y)
                lineTo(x + 1f, y)
            }
            val stroke = GestureDescription.StrokeDescription(path, 0L, 45L)
            val g = GestureDescription.Builder().addStroke(stroke).build()
            val ok = dispatchGesture(g, object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) { busy = false }
                override fun onCancelled(gestureDescription: GestureDescription?) { busy = false }
            }, handler)
            if (!ok) busy = false
        }
    }
}
