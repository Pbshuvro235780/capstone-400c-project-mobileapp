# Bangla Emotion - installable Android app (APK)

A normal app: install the APK, open, tap the microphone. No Expo Go, no PC on the same Wi-Fi.
The AI model (380 MB) runs on your **server** (the Django + Docker backend in `ser-app`); the app has the server address built in.

## Build the APK (on any PC with Node.js)
```bash
npx create-expo-app@latest bangla-emotion --template blank
cd bangla-emotion
npx expo install expo-audio @react-native-async-storage/async-storage
```
1. Replace the generated **App.js** with App.js from this folder.
2. Open the generated **app.json** and add/merge the keys from `app.json.example` (name, android.package, permissions, the expo-audio plugin). Keep the generated icon/splash entries.
3. Copy **eas.json** from this folder and replace `https://PUT-YOUR-SERVER-ADDRESS-HERE` with your real HTTPS server address (see `ser-app/DEPLOY.md`).
4. Build in the cloud (free Expo account):
```bash
npm i -g eas-cli
eas login
eas init
eas build -p android --profile preview
```
5. When it finishes you get a link/QR: open it on the phone, download the **APK**, allow "install unknown apps", install. Done.

## iPhone
A self-built iOS app needs a paid Apple developer account. For demos on iPhone use Expo Go (`npx expo start`, then set the server address in the gear menu).

## Changing the server address later
Tap the gear icon in the app and type the new address (useful when a free tunnel link changes). To bake a new address in, edit eas.json and rebuild.
