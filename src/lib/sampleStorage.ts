import { SavedSample } from '../types/manifest';

const STORAGE_KEY = 'atdigit_saved_samples_v3';
const IDB_NAME = 'atdigit_repair_db_v3';
const IDB_STORE = 'samples_backup';
const IDB_KEY = 'current_set';

export function isValidSavedSample(item: unknown): item is SavedSample {
  if (!item || typeof item !== 'object') return false;
  const s = item as Partial<SavedSample>;
  return (
    typeof s.id === 'string' &&
    typeof s.trueLabel === 'number' &&
    Array.isArray(s.input64x64) &&
    s.input64x64.length === 4096
  );
}

export function loadSamplesFromLocalStorage(): SavedSample[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidSavedSample);
  } catch {
    return [];
  }
}

export function saveSamplesToLocalStorage(samples: SavedSample[]): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
  } catch {
    // ignore storage quota errors; IndexedDB mirror still retains full set
  }
}

function openIdb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === 'undefined' || !('indexedDB' in window)) {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = window.indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('IndexedDB open failed'));
  });
}

export async function loadSamplesFromIndexedDb(): Promise<SavedSample[] | null> {
  try {
    const db = await openIdb();
    return await new Promise((resolve) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const store = tx.objectStore(IDB_STORE);
      const req = store.get(IDB_KEY);
      req.onsuccess = () => {
        db.close();
        if (Array.isArray(req.result)) {
          resolve(req.result.filter(isValidSavedSample));
        } else {
          resolve(null);
        }
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    });
  } catch {
    return null;
  }
}

export async function saveSamplesToIndexedDb(samples: SavedSample[]): Promise<void> {
  try {
    const db = await openIdb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      const store = tx.objectStore(IDB_STORE);
      store.put(samples, IDB_KEY);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    });
  } catch {
    // ignore IndexedDB errors
  }
}
