//! The few things only Android's Java side can do: the microphone permission and sharing a file.

use jni::objects::{JObject, JValue};
use jni::{JNIEnv, JavaVM};

use android_activity::AndroidApp;

const MICROPHONE: &str = "android.permission.RECORD_AUDIO";

type Result<T> = std::result::Result<T, String>;

fn java<T>(app: &AndroidApp, f: impl FnOnce(&mut JNIEnv, &JObject) -> jni::errors::Result<T>) -> Result<T> {
    // SAFETY: both pointers belong to the running activity, which outlives this call.
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) }.map_err(|e| e.to_string())?;
    let activity = unsafe { JObject::from_raw(app.activity_as_ptr().cast()) };
    let mut env = vm.attach_current_thread().map_err(|e| e.to_string())?;
    let result = env.with_local_frame(32, |env| f(env, &activity));
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_describe();
        let _ = env.exception_clear();
    }
    result.map_err(|e| format!("Android refused: {e}"))
}

pub fn may_record(app: &AndroidApp) -> bool {
    java(app, |env, activity| {
        let name = env.new_string(MICROPHONE)?;
        let answer = env.call_method(activity, "checkSelfPermission", "(Ljava/lang/String;)I", &[(&name).into()])?;
        Ok(answer.i()? == 0)
    })
    .unwrap_or(false)
}

pub fn ask_to_record(app: &AndroidApp) -> Result<()> {
    java(app, |env, activity| {
        let name = env.new_string(MICROPHONE)?;
        let names = env.new_object_array(1, "java/lang/String", &name)?;
        env.call_method(activity, "requestPermissions", "([Ljava/lang/String;I)V", &[(&names).into(), JValue::Int(1)])?;
        Ok(())
    })
}

/// Goes to the background, as the Back button should.
pub fn leave(app: &AndroidApp) -> Result<()> {
    java(app, |env, activity| {
        env.call_method(activity, "moveTaskToBack", "(Z)Z", &[JValue::Bool(1)])?;
        Ok(())
    })
}

/// Puts the file in Downloads and opens Android's share sheet for it.
pub fn share(app: &AndroidApp, name: &str, data: &[u8]) -> Result<()> {
    java(app, |env, activity| {
        let values = env.new_object("android/content/ContentValues", "()V", &[])?;
        for (key, value) in [("_display_name", name), ("mime_type", "application/zip")] {
            let (key, value) = (env.new_string(key)?, env.new_string(value)?);
            let put = "(Ljava/lang/String;Ljava/lang/String;)V";
            env.call_method(&values, "put", put, &[(&key).into(), (&value).into()])?;
        }
        let class = "android/provider/MediaStore$Downloads";
        let folder = env.get_static_field(class, "EXTERNAL_CONTENT_URI", "Landroid/net/Uri;")?.l()?;
        let resolver =
            env.call_method(activity, "getContentResolver", "()Landroid/content/ContentResolver;", &[])?.l()?;
        let insert = "(Landroid/net/Uri;Landroid/content/ContentValues;)Landroid/net/Uri;";
        let uri = env.call_method(&resolver, "insert", insert, &[(&folder).into(), (&values).into()])?.l()?;
        let open = "(Landroid/net/Uri;)Ljava/io/OutputStream;";
        let stream = env.call_method(&resolver, "openOutputStream", open, &[(&uri).into()])?.l()?;
        let bytes = env.byte_array_from_slice(data)?;
        env.call_method(&stream, "write", "([B)V", &[(&bytes).into()])?;
        env.call_method(&stream, "close", "()V", &[])?;

        let action = env.new_string("android.intent.action.SEND")?;
        let intent = env.new_object("android/content/Intent", "(Ljava/lang/String;)V", &[(&action).into()])?;
        let kind = env.new_string("application/zip")?;
        let returns = "Landroid/content/Intent;";
        env.call_method(&intent, "setType", format!("(Ljava/lang/String;){returns}"), &[(&kind).into()])?;
        let extra = env.new_string("android.intent.extra.STREAM")?;
        let put = format!("(Ljava/lang/String;Landroid/os/Parcelable;){returns}");
        env.call_method(&intent, "putExtra", put, &[(&extra).into(), (&uri).into()])?;
        env.call_method(&intent, "addFlags", format!("(I){returns}"), &[JValue::Int(1)])?; // may read the file
        let choose = format!("(Landroid/content/Intent;Ljava/lang/CharSequence;){returns}");
        let none = JObject::null();
        let args = [(&intent).into(), (&none).into()];
        let chooser = env.call_static_method("android/content/Intent", "createChooser", choose, &args)?.l()?;
        env.call_method(activity, "startActivity", "(Landroid/content/Intent;)V", &[(&chooser).into()])?;
        Ok(())
    })
}
