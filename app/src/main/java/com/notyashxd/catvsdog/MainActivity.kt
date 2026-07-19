package com.notyashxd.catvsdog

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.AssetFileDescriptor
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.MappedByteBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

class MainActivity : AppCompatActivity() {

    private lateinit var imageView: ImageView
    private lateinit var btnCamera: Button
    private lateinit var btnGallery: Button
    private lateinit var btnPredict: Button
    private lateinit var txtResult: TextView
    private lateinit var txtConfidence: TextView

    private lateinit var interpreter: Interpreter

    private var bitmap: Bitmap? = null

    companion object {
        private const val IMAGE_SIZE = 150
        private const val CAMERA_PERMISSION = 100
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        btnCamera = findViewById(R.id.btnCamera)
        btnGallery = findViewById(R.id.btnGallery)
        btnPredict = findViewById(R.id.btnPredict)
        txtResult = findViewById(R.id.txtResult)
        txtConfidence = findViewById(R.id.txtConfidence)

        try {
            interpreter = Interpreter(loadModel())
        } catch (e: Exception) {
            Toast.makeText(this, "Model Loading Failed", Toast.LENGTH_LONG).show()
            e.printStackTrace()
        }

        btnGallery.setOnClickListener {
            openGallery()
        }

        btnCamera.setOnClickListener {
            checkCameraPermission()
        }

        btnPredict.setOnClickListener {

            if (bitmap == null) {
                Toast.makeText(this, "Please Select Image", Toast.LENGTH_SHORT).show()
            } else {
                predictImage(bitmap!!)
            }
        }
    }

    private fun loadModel(): MappedByteBuffer {

        val fileDescriptor: AssetFileDescriptor =
            assets.openFd("cat_dog_model.tflite")

        val inputStream =
            FileInputStream(fileDescriptor.fileDescriptor)

        val fileChannel =
            inputStream.channel

        val startOffset =
            fileDescriptor.startOffset

        val declaredLength =
            fileDescriptor.declaredLength

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            startOffset,
            declaredLength
        )
    }
    // -------------------- Gallery --------------------

    private val galleryLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->

            uri?.let {

                bitmap = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {

                    val source = ImageDecoder.createSource(contentResolver, uri)
                    ImageDecoder.decodeBitmap(source)

                } else {

                    MediaStore.Images.Media.getBitmap(contentResolver, uri)

                }

                imageView.setImageBitmap(bitmap)

            }
        }

    private fun openGallery() {
        galleryLauncher.launch("image/*")
    }

    // -------------------- Camera --------------------

    private val cameraLauncher =
        registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bmp: Bitmap? ->

            if (bmp != null) {

                bitmap = bmp

                imageView.setImageBitmap(bitmap)

            }

        }

    private fun checkCameraPermission() {

        if (ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.CAMERA
            ) == PackageManager.PERMISSION_GRANTED
        ) {

            openCamera()

        } else {

            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.CAMERA),
                CAMERA_PERMISSION
            )

        }

    }

    private fun openCamera() {

        cameraLauncher.launch(null)

    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray
    ) {

        super.onRequestPermissionsResult(
            requestCode,
            permissions,
            grantResults
        )

        if (requestCode == CAMERA_PERMISSION) {

            if (grantResults.isNotEmpty()
                && grantResults[0] == PackageManager.PERMISSION_GRANTED
            ) {

                openCamera()

            } else {

                Toast.makeText(
                    this,
                    "Camera Permission Denied",
                    Toast.LENGTH_SHORT
                ).show()

            }

        }

    }
    // -------------------- Prediction --------------------

    private fun predictImage(bitmap: Bitmap) {

        // Resize image to model input size
        val resizedBitmap = Bitmap.createScaledBitmap(
            bitmap,
            IMAGE_SIZE,
            IMAGE_SIZE,
            true
        )

        // Create input buffer
        val inputBuffer = ByteBuffer.allocateDirect(4 * IMAGE_SIZE * IMAGE_SIZE * 3)
        inputBuffer.order(ByteOrder.nativeOrder())

        val intValues = IntArray(IMAGE_SIZE * IMAGE_SIZE)

        resizedBitmap.getPixels(
            intValues,
            0,
            IMAGE_SIZE,
            0,
            0,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        var pixel = 0

        for (i in 0 until IMAGE_SIZE) {

            for (j in 0 until IMAGE_SIZE) {

                val value = intValues[pixel++]

                // Normalize RGB values to 0-1
                inputBuffer.putFloat(((value shr 16) and 0xFF) / 255.0f)
                inputBuffer.putFloat(((value shr 8) and 0xFF) / 255.0f)
                inputBuffer.putFloat((value and 0xFF) / 255.0f)

            }
        }

        // Output array for sigmoid model
        val output = Array(1) { FloatArray(1) }

        interpreter.run(inputBuffer, output)

        val score = output[0][0]

        if (score >= 0.5f) {

            txtResult.text = "Prediction : Dog 🐶"

            txtConfidence.text =
                "Confidence : %.2f %%".format(score * 100)

        } else {

            txtResult.text = "Prediction : Cat 🐱"

            txtConfidence.text =
                "Confidence : %.2f %%".format((1 - score) * 100)

        }

    }
    override fun onDestroy() {
        super.onDestroy()

        if (::interpreter.isInitialized) {
            interpreter.close()
        }
    }
}
