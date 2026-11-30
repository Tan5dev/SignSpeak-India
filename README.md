# SignSpeak India

**SignSpeak India** is an accessibility-focused Indian Sign Language (ISL) communication assistant built with React, TypeScript, Tailwind CSS, MediaPipe Tasks Vision, and the browser Web Speech API.

All webcam capture and 21-point dual-hand landmark detection run strictly inside the user's browser—no camera frames are sent to external servers or language models.

---

## Key Capabilities

- **Live Translator Workspace**:
  - Browser webcam integration with graceful permission handling and clear error guidance.
  - Real-time MediaPipe `HandLandmarker` tracking up to **2 hands** (42 3D landmarks) with anatomical skeleton visualization on an aligned `<canvas>` overlay.
  - Honest recognition status indicators (displays `Landmarks detected – recognition model not connected` whenever hands are tracked without a trained ISL classifier).
  - Clear Text control, confidence indicator (`tabular-nums`), and timestamped Translation History.
- **Modular Machine Learning Interface (`ISLGestureRecognizer.ts`)**:
  - Clean `ISLRecognitionModel` TypeScript interface with temporal sequence buffering (`sequenceWindowSize`) for plugging in custom TensorFlow.js, ONNX Runtime Web, or MediaPipe `.task` ISL models.
  - Intentionally never guesses or invents sign labels from raw hand landmarks.
- **Decoupled English Text-to-Speech (`SpeechService.ts`)**:
  - Uses `window.speechSynthesis` independently from recognition, prioritizing `en-IN` voices with selectable voice and speech rate.
- **Additional Pages**:
  - **Home**: Overview, privacy-first pipeline, and quick launch.
  - **Live Translator**: Interactive camera, landmark canvas, recognition readout, TTS, and history.
  - **ISL Learning Library**: Searchable and filterable guide to foundational ISL greetings, essential phrases, and two-handed alphabet shapes with spoken English previews.
  - **About the Project**: Accessibility mission, local browser architecture, and custom ML integration steps.
  - **Team**: Contributors and focus areas.

---

## Project Structure

```text
public/
  mediapipe/
    models/hand_landmarker.task   # Local MediaPipe Hand Landmarker model
    wasm/                         # Local MediaPipe WASM runtime files
src/
  components/
    BrandMark.tsx
    Footer.tsx
    Navbar.tsx
    SignPostureGraphic.tsx
  data/
    islLibraryData.ts
  pages/
    AboutPage.tsx
    HomePage.tsx
    LearningLibraryPage.tsx
    LiveTranslatorPage.tsx
    TeamPage.tsx
  services/
    recognition/
      ISLGestureRecognizer.ts     # Custom ISL ML model interface & engine
    speech/
      SpeechService.ts            # Decoupled browser SpeechSynthesis wrapper
    vision/
      HandTrackerService.ts       # MediaPipe Tasks Vision HandLandmarker wrapper
  types/
    isl.ts
  App.tsx
  index.css
  main.tsx
```

---

## Local Setup Instructions

1. **Install dependencies**:
   ```bash
   npm install
   ```

2. **Verify MediaPipe assets**:
   Ensure `public/mediapipe/wasm/` contains the `@mediapipe/tasks-vision` WASM files and `public/mediapipe/models/hand_landmarker.task` is present (already bundled in `public/mediapipe/`). If updating `@mediapipe/tasks-vision`, copy `node_modules/@mediapipe/tasks-vision/wasm/*` into `public/mediapipe/wasm/`.

3. **Start the development server**:
   ```bash
   npm run dev
   ```
   Open `http://localhost:3000` in a modern desktop or mobile browser (Chrome, Edge, Safari, or Firefox).

4. **Grant webcam permission**:
   Navigate to **Live Translator** and click **Start Camera**. Note that browser webcam access requires `https://` or `localhost`.

5. **Type-check & build for production**:
   ```bash
   npm run lint
   npm run build
   ```

---

## Connecting a Custom ISL Machine Learning Model

Implement the `ISLRecognitionModel` interface in `src/services/recognition/ISLGestureRecognizer.ts`:

```ts
import {
  islRecognitionEngine,
  type ISLRecognitionModel,
} from './services/recognition/ISLGestureRecognizer';

const customISLModel: ISLRecognitionModel = {
  metadata: {
    id: 'isl-lstm-v1',
    name: 'Custom ISL Sequence Classifier',
    version: '1.0.0',
    supportedLabels: ['Namaste', 'Thank You', 'Help', 'Water'],
    requiresSequence: true,
    sequenceWindowSize: 16,
  },
  isReady: () => true,
  predict: (hands, sequenceWindow) => {
    // Run TensorFlow.js / ONNX inference over normalized landmarks
    return { label: 'Namaste', confidence: 0.94 };
  },
};

await islRecognitionEngine.registerModel(customISLModel);
```
