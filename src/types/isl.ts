export type PageId =
  | 'home'
  | 'translator'
  | 'dataset'
  | 'research'
  | 'library'
  | 'about'
  | 'team';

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
  | 'recognized'
  | 'error';

export interface RecognitionOutput {
  status: 'recognized' | 'model_not_connected' | 'insufficient_data' | 'unknown_sign';
  recognizedText: string | null;
  confidence: number | null;
  modelName: string | null;
  modelVersion?: string;
  inferenceLatencyMs?: number;
  isNewStabilizedEvent?: boolean;
  alternatives?: Array<{ label: string; confidence: number }>;
  message: string;
  timestamp: number;
}

export interface TranslationHistoryItem {
  id: string;
  text: string;
  confidence: number | null;
  source: 'isl-model' | 'speech-test';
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
