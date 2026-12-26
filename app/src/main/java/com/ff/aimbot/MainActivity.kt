package com.ff.aimbot

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.SeekBar
import android.widget.TextView

class MainActivity : Activity() {

    private lateinit var prefs: SharedPreferences
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        prefs = getSharedPreferences("cfg", Context.MODE_PRIVATE)
        status = findViewById(R.id.status)

        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 1)
        }

        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager

        findViewById<Button>(R.id.btnAcc).setOnClickListener {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }

        findViewById<Button>(R.id.btnStart).setOnClickListener {
            if (AimService.instance == null) {
                status.text = "Ative o FF Aimbot em Acessibilidade primeiro"
                startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            } else {
                @Suppress("DEPRECATION")
                startActivityForResult(mpm.createScreenCaptureIntent(), 100)
            }
        }

        findViewById<Button>(R.id.btnStop).setOnClickListener {
            startService(Intent(this, VisionService::class.java).setAction(VisionService.ACTION_STOP))
            status.text = "Parado"
        }

        val bTrig = findViewById<Button>(R.id.btnTrig)
        val mostraTrig = {
            bTrig.text = if (prefs.getBoolean("trig", false)) "Triggerbot: LIGADO" else "Triggerbot: DESLIGADO"
        }
        mostraTrig()
        bTrig.setOnClickListener {
            prefs.edit().putBoolean("trig", !prefs.getBoolean("trig", false)).apply()
            mostraTrig()
            status.text = if (prefs.getBoolean("trig", false))
                "Triggerbot LIGADO: desligue o Tiro Automatico no jogo" else "Triggerbot desligado"
        }

        findViewById<Button>(R.id.btnTest).setOnClickListener {
            val w = window.decorView.width.toFloat()
            val h = window.decorView.height.toFloat()
            val fx = prefs.getFloat("fx", 0.88f)
            val fy = prefs.getFloat("fy", 0.74f)
            AimService.instance?.tap(w * fx, h * fy)
            status.text = "Toque enviado (veja com Mostrar toques)"
        }

        bind(R.id.sens,  R.id.sensV,  "sens",  0.20f, 1.20f, 0.60f, "%.2f")
        bind(R.id.passo, R.id.passoV, "passo", 80f,   900f,  420f,  "%.0f")
        bind(R.id.dead,  R.id.deadV,  "dead",  2f,    40f,   10f,   "%.0f")
        bind(R.id.dur,   R.id.durV,   "dur",   10f,   120f,  25f,   "%.0f")
        bind(R.id.fov,   R.id.fovV,   "fov",   0.35f, 0.90f, 0.50f, "%.2f")
        bind(R.id.heady, R.id.headyV, "heady", 0.04f, 0.26f, 0.10f, "%.2f")
        bind(R.id.fx,    R.id.fxV,    "fx",    0.50f, 1.00f, 0.88f, "%.2f")
        bind(R.id.fy,    R.id.fyV,    "fy",    0.20f, 0.95f, 0.74f, "%.2f")
    }

    @Suppress("DEPRECATION")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 100) return
        if (resultCode == RESULT_OK && data != null) {
            val i = Intent(this, VisionService::class.java).apply {
                action = VisionService.ACTION_START
                putExtra("code", resultCode)
                putExtra("data", data)
            }
            startForegroundService(i)
            status.text = "LIGADO - abra o jogo (celular na horizontal)"
        } else {
            status.text = "Permissao de captura negada"
        }
    }

    private fun bind(sbId: Int, tvId: Int, key: String, mn: Float, mx: Float, def: Float, fmt: String) {
        val sb = findViewById<SeekBar>(sbId)
        val tv = findViewById<TextView>(tvId)
        val v = prefs.getFloat(key, def)
        sb.progress = (((v - mn) / (mx - mn)) * 100).toInt().coerceIn(0, 100)
        tv.text = String.format(fmt, v)

        sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar, p: Int, fromUser: Boolean) {
                val nv = mn + (mx - mn) * p / 100f
                prefs.edit().putFloat(key, nv).apply()
                tv.text = String.format(fmt, nv)
            }
            override fun onStartTrackingTouch(s: SeekBar) {}
            override fun onStopTrackingTouch(s: SeekBar) {}
        })
    }
}
