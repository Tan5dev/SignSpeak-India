export type PageId =
  | 'home'
  | 'translator'
  | 'dataset'
  | 'research'
  | 'library'
  | 'about'
  | 'team';

export type GestureCategory = 'ISL_SIGN' | 'HAND_ACTION';

export type RecognitionMode = 'ISL_SIGN' | 'HAND_ACTION' | 'AUTO';

export type ModelReadinessState =
  | 'READY'
  | 'MODEL_NOT_TRAINED'
  | 'MODEL_NOT_LOADED';

export interface ModelCalibrationProfile {
  method: 'temperature_scaling' | 'isotonic' | 'uncalibrated';
  temperature: number;
  calibratedAtEvaluation: boolean;
  note?: string;
}

export interface HandLandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export interface DetectedHand {
  landmarks: HandLandmarkPoint[];
  worldLandmarks?: HandLandmarkPoint[];
  handedness: 'Left' | 'Right' | 'Unknown';
  score: number;
}

export type CameraState =
  | 'idle'
  | 'requesting_permission'
  | 'loading_tracker'
  | 'active'
  | 'error';

export type RecognitionStatus =
  | 'camera_off'
  | 'initializing'
  | 'no_hand'
  | 'landmarks_no_model'
  | 'unknown_sign'
  | 'ambiguous_sign'
  | 'recognized'
  | 'error';

export interface CategoryPredictionCandidate {
  category: GestureCategory;
  label: string;
  rawConfidence: number;
  calibratedConfidence: number;
  isCalibrated: boolean;
  thresholdApplied: number;
  passedThreshold: boolean;
  modelName: string;
  modelVersion: string;
}

export interface RecognitionOutput {
  status:
    | 'recognized'
    | 'model_not_connected'
    | 'insufficient_data'
    | 'unknown_sign'
    | 'ambiguous_sign';
  readinessState?: ModelReadinessState;
  outcomeTag?: 'UNKNOWN' | 'AMBIGUOUS' | 'MODEL_NOT_TRAINED' | 'MODEL_NOT_LOADED';
  mode?: RecognitionMode;
  category?: GestureCategory;
  recognizedText: string | null;
  confidence: number | null;
  calibratedConfidence?: number | null;
  isCalibrated?: boolean;
  modelName: string | null;
  modelVersion?: string;
  inferenceLatencyMs?: number;
  isNewStabilizedEvent?: boolean;
  alternatives?: Array<{ label: string; confidence: number }>;
  categoryCandidates?: CategoryPredictionCandidate[];
  message: string;
  timestamp: number;
}

export interface TranslationHistoryItem {
  id: string;
  text: string;
  confidence: number | null;
  source: 'isl-model' | 'speech-test';
  category?: GestureCategory;
  timestamp: number;
  handCount: number;
}

export type ISLCategory = 'Greetings' | 'Essential' | 'Alphabet & Numbers';

export type HandUsageType = 'One-Handed' | 'Two-Handed';

export interface ISLSignEntry {
  id: string;
  term: string;
  category: ISLCategory;
  handUsage: HandUsageType;
  difficulty: 'Beginner' | 'Intermediate';
  summary: string;
  steps: string[];
  handShapeNote: string;
  examplePhrase: string;
  postureType:
    | 'namaste'
    | 'thank_you'
    | 'please'
    | 'sorry'
    | 'welcome'
    | 'help'
    | 'water'
    | 'food'
    | 'hospital'
    | 'yes'
    | 'no'
    | 'understand'
    | 'letter_a'
    | 'letter_b'
    | 'letter_c'
    | 'number_one'
    | 'number_five';
}

export interface TeamMember {
  id: string;
  name: string;
  role: string;
  specialty: string;
  bio: string;
  imagePath: string;
  initials: string;
}
