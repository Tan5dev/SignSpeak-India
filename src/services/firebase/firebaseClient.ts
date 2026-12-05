import { getApps, initializeApp, type FirebaseApp } from 'firebase/app';
import { getAuth, GoogleAuthProvider, type Auth } from 'firebase/auth';
import { doc, getDocFromServer, getFirestore, type Firestore } from 'firebase/firestore';
import firebaseConfig from '../../../firebase-applet-config.json';

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

const app: FirebaseApp =
  getApps().length > 0 ? getApps()[0] : initializeApp(firebaseConfig);

export const db: Firestore = getFirestore(
  app,
  firebaseConfig.firestoreDatabaseId
);
export const auth: Auth = getAuth(app);
export const googleProvider = new GoogleAuthProvider();
googleProvider.setCustomParameters({ prompt: 'select_account' });

export const FIREBASE_CONSOLE_DB_URL = `https://console.firebase.google.com/project/${firebaseConfig.projectId}/firestore/databases/${firebaseConfig.firestoreDatabaseId}/data`;

let connectionChecked = false;
let connectionStatus: 'unknown' | 'reachable' | 'offline' = 'unknown';

export async function testConnection(): Promise<'reachable' | 'offline'> {
  if (connectionChecked && connectionStatus !== 'unknown') {
    return connectionStatus;
  }
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
    connectionStatus = 'reachable';
  } catch (error) {
    if (
      error instanceof Error &&
      error.message.toLowerCase().includes('the client is offline')
    ) {
      connectionStatus = 'offline';
      console.error('Please check your Firebase configuration (client appears offline).');
    } else {
      // Permission denied or missing probe doc still confirms server reachability
      connectionStatus = 'reachable';
    }
  } finally {
    connectionChecked = true;
  }
  return connectionStatus;
}

// Validate connection on module initialization
void testConnection();

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    operationType,
    path,
    authInfo: {
      userId: auth.currentUser?.uid ?? null,
      email: auth.currentUser?.email ?? null,
      emailVerified: auth.currentUser?.emailVerified ?? null,
      isAnonymous: auth.currentUser?.isAnonymous ?? null,
      tenantId: auth.currentUser?.tenantId ?? null,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) ?? [],
    },
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

export function formatSyncErrorMessage(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  if (raw.includes('Quota exceeded for quota metric') || raw.includes('Quota exceeded')) {
    return `Firestore daily free-tier quota exceeded (resets midnight Pacific). Manage database at ${FIREBASE_CONSOLE_DB_URL}?openUpgradeDialog=true`;
  }
  try {
    const parsed = JSON.parse(raw) as Partial<FirestoreErrorInfo>;
    if (parsed.error && parsed.operationType) {
      if (parsed.error.includes('permission') || parsed.error.includes('PERMISSION_DENIED')) {
        return `Permission denied during Firestore ${parsed.operationType} on "${parsed.path ?? 'unknown'}". Ensure you are signed in with a verified Google account.`;
      }
      return `Firestore ${parsed.operationType} error: ${parsed.error}`;
    }
  } catch {
    // Not structured JSON; return clean message
  }
  return raw;
}
