"""Versioned SQLite frame inventory and exact presentation-time selection."""
import json
import sqlite3
from contextlib import closing, contextmanager
from fractions import Fraction
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

from .jobs import resolve_project
from .video_media import check_stamp, frame_inventory, probe_video, source_identity

SCHEMA = 2
DDL = """
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE frames (
    frame_index INTEGER PRIMARY KEY, frame_id TEXT NOT NULL UNIQUE,
    pts INTEGER NOT NULL, pts_origin TEXT NOT NULL, duration_ticks INTEGER,
    width INTEGER NOT NULL, height INTEGER NOT NULL,
    frame_path TEXT, frame_sha256 TEXT, frame_bytes INTEGER,
    extraction_status TEXT NOT NULL DEFAULT 'pending', extraction_error TEXT,
    analysis_status TEXT NOT NULL DEFAULT 'pending', analysis_error TEXT, analysis_identity TEXT, analysis_run TEXT,
    mask_result TEXT, mask_cache TEXT, mask_coverage REAL, mask_path TEXT, mask_sha256 TEXT,
    repair_status TEXT NOT NULL DEFAULT 'pending', skip_reason TEXT,
    inference_jobs TEXT NOT NULL DEFAULT '[]', output_path TEXT
);
CREATE INDEX frames_pts ON frames (pts);
"""


def migrate(db, name):
    with db:
        db.execute('BEGIN IMMEDIATE')
        version = db.execute('PRAGMA user_version').fetchone()[0]
        if version == SCHEMA:
            return
        if version != 1:
            raise ValueError('Unsupported video manifest schema')
        for column in ('output_sha256', 'repair_key', 'repair_error'):
            db.execute(f'ALTER TABLE frames ADD COLUMN {column} TEXT')
        db.execute('ALTER TABLE frames ADD COLUMN repair_attempt_id INTEGER')
        db.execute("""CREATE TABLE repair_attempts (
            id INTEGER PRIMARY KEY, frame_index INTEGER NOT NULL REFERENCES frames(frame_index),
            state TEXT NOT NULL, repair_key TEXT NOT NULL, settings TEXT NOT NULL,
            frame_sha256 TEXT NOT NULL, mask_sha256 TEXT NOT NULL, analysis_identity TEXT NOT NULL,
            job_path TEXT, output_path TEXT, output_sha256 TEXT, requests INTEGER NOT NULL DEFAULT 0,
            elapsed_seconds REAL, error TEXT)""")
        db.execute('CREATE INDEX repair_attempts_frame ON repair_attempts (frame_index, id)')
        db.execute("""UPDATE frames SET output_path = ? || frame_path, output_sha256 = frame_sha256
                      WHERE repair_status='skipped' AND frame_path IS NOT NULL""", (f'videos/{name}/',))
        db.execute(f'PRAGMA user_version={SCHEMA}')

def video_directory(projects, project_name, name):
    project = resolve_project(projects, project_name)
    if not (project / 'project.yaml').is_file():
        raise ValueError(f'Project does not exist: {project_name}')
    root = project / 'videos'
    if root.resolve() != project.resolve() / 'videos':
        raise ValueError('Videos directory must remain inside the project')
    directory = resolve_project(root, name)
    if directory.is_symlink():
        raise ValueError('Video manifest directory must not be a symlink')
    return directory


def atomic_bytes(path, data):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix='.frame-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def writer_lock(directory):
    # A separate SQLite lock serializes writers while per-frame commits stay visible.
    path = directory / '.writer.sqlite3'
    if path.is_symlink():
        raise ValueError('Video writer lock must not be a symlink')
    with closing(sqlite3.connect(path, timeout=0)) as lock:
        try:
            lock.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError as error:
            raise RuntimeError('Another video write operation is active') from error
        yield


class Manifest:
    def __init__(self, directory, db):
        self.directory = directory
        self.db = db
        self.db.row_factory = sqlite3.Row

    @classmethod
    @contextmanager
    def open(cls, directory, *, readonly=False):
        path = directory / 'manifest.sqlite3'
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Video manifest does not exist: {path}')
        connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) if readonly else sqlite3.connect(path)
        with closing(connection) as db:
            if db.execute('PRAGMA user_version').fetchone()[0] != SCHEMA:
                if readonly:
                    raise ValueError('Update the video inventory with video-status before read-only planning')
                migrate(db, directory.name)
            yield cls(directory, db)

    def writer(self):
        return writer_lock(self.directory)

    def setting(self, key, default=None):
        row = self.db.execute('SELECT value FROM settings WHERE key = ?', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key, value):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO settings VALUES (?, ?)', (key, json.dumps(value)))

    @property
    def metadata(self):
        return self.setting('video')

    @property
    def time_base(self):
        return Fraction(self.metadata['video']['time_base'])

    def verify_source(self):
        metadata = self.metadata
        path = Path(metadata['source'])
        identity, stamp = source_identity(path)
        if any(metadata[key] != value for key, value in identity.items()):
            raise ValueError('Video source content changed. Create a new manifest for this source.')
        return path, stamp

    def select(self, selection=None):
        selection = selection or {'kind': 'all'}
        kind = selection['kind']
        if kind == 'frame':
            return 'frame_index = ?', (selection['start'],)
        if kind == 'frames':
            return 'frame_index >= ? AND frame_index < ?', (selection['start'], selection['end'])
        if kind == 'times':
            base = self.time_base
            return 'pts >= ? AND pts < ?', tuple(ceil(Fraction(selection[k]) / base) for k in ('start', 'end'))
        if kind != 'all':
            raise ValueError('Unknown frame selection')
        return '1', ()

    def rows(self, selection=None):
        clause, values = self.select(selection)
        return self.db.execute(f'SELECT * FROM frames WHERE {clause} ORDER BY frame_index', values)

    def update(self, index, **values):
        columns = ', '.join(f'{key} = ?' for key in values)
        with self.db:
            self.db.execute(f'UPDATE frames SET {columns} WHERE frame_index = ?', (*values.values(), index))

    def artifact(self, relative):
        target = self.directory / relative
        root = self.directory.resolve()
        resolved = target.resolve()
        if resolved != root / relative or not resolved.is_relative_to(root):
            raise ValueError(f'Frame artifact must stay inside the manifest: {relative}')
        return target


def create_manifest(directory, path):
    path = path.expanduser().resolve(strict=True)
    final = directory / 'manifest.sqlite3'
    if final.exists():
        with Manifest.open(directory) as existing:
            if existing.metadata['source'] != str(path):
                raise ValueError('Manifest already exists for a different source path')
            existing.verify_source()
        return final
    metadata, stamp = probe_video(path)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, prefix='.inventory-', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript(DDL)
            db.execute('PRAGMA user_version = 1')
            db.execute('INSERT INTO settings VALUES (?, ?)', ('video', json.dumps(metadata)))
            with db:
                db.executemany(
                    'INSERT INTO frames(frame_index, frame_id, pts, pts_origin, duration_ticks, width, height) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?)',
                    ((index, f'frame-{index:09d}', pts, origin, duration, *size)
                     for index, pts, origin, duration, size in frame_inventory(path, metadata['video'])))
            check_stamp(path, stamp)
            migrate(db, directory.name)
        # Share the writer lock so publication cannot replace an existing inventory.
        with writer_lock(directory):
            if final.exists() or final.is_symlink():
                raise ValueError('A video manifest was created concurrently; rerun the command')
            check_stamp(path, stamp)
            temporary.rename(final)
    finally:
        temporary.unlink(missing_ok=True)
    return final
