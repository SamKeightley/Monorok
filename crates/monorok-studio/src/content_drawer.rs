//! Collapsible Content Drawer (`Ctrl+Space`) & Incremental Asset Index (`TOOL-011`).
//!
//! Combines UE5's collapsible Content Drawer, Godot's `FileSystem` filter & drag-and-drop, and
//! O3DE's incremental Asset Processor scanning into a zero-dependency deterministic index.

use std::fs;
use std::path::{Path, PathBuf};

/// Semantic asset category surfaced in the Studio Content Drawer filter strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DrawerAssetKind {
    Scene,
    Prefab,
    Script,
    Shader,
    Mesh,
    Texture,
    Audio,
    CookedAsset,
    Other,
}

impl DrawerAssetKind {
    pub const FILTERS: [Option<Self>; 8] = [
        None,
        Some(Self::Scene),
        Some(Self::Prefab),
        Some(Self::Script),
        Some(Self::Shader),
        Some(Self::Mesh),
        Some(Self::Texture),
        Some(Self::Audio),
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scene => "Scene",
            Self::Prefab => "Prefab",
            Self::Script => "Luau",
            Self::Shader => "Slang",
            Self::Mesh => "Mesh",
            Self::Texture => "Texture",
            Self::Audio => "Audio",
            Self::CookedAsset => "MRK",
            Self::Other => "File",
        }
    }

    #[must_use]
    pub fn from_extension(ext: &str) -> Self {
        match ext.to_ascii_lowercase().as_str() {
            "mrks" | "mrke" => Self::Scene,
            "mrkp" => Self::Prefab,
            "luau" | "lua" => Self::Script,
            "slang" | "wgsl" => Self::Shader,
            "obj" | "gltf" | "glb" => Self::Mesh,
            "png" | "jpg" | "jpeg" | "webp" | "tga" => Self::Texture,
            "wav" | "ogg" => Self::Audio,
            "mrk" | "mrkpak" => Self::CookedAsset,
            _ => Self::Other,
        }
    }
}

/// Indexed file entry displayed inside the Content Drawer grid/list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrawerAssetEntry {
    pub rel_path: String,
    pub display_name: String,
    pub kind: DrawerAssetKind,
    pub size_bytes: u64,
}

/// Stateful collapsible Content Drawer (`Ctrl+Space` in UE5) with deterministic sorted index.
#[derive(Clone, Debug, Default)]
pub struct ContentDrawerState {
    pub open: bool,
    pub pinned: bool,
    pub search_query: String,
    pub kind_filter: Option<DrawerAssetKind>,
    pub entries: Vec<DrawerAssetEntry>,
    pub root_dir: PathBuf,
}

impl ContentDrawerState {
    #[must_use]
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            open: false,
            pinned: false,
            search_query: String::new(),
            kind_filter: None,
            entries: Vec::new(),
            root_dir: root_dir.into(),
        }
    }

    pub fn toggle_open(&mut self) {
        self.open = !self.open;
    }

    /// Deterministically scans `self.root_dir` (up to `max_depth` levels) and populates `entries`.
    pub fn refresh_index(&mut self, max_depth: usize) -> usize {
        self.entries.clear();
        let root = self.root_dir.clone();
        if root.exists() {
            Self::walk_dir(&root, &root, 0, max_depth, &mut self.entries);
        }
        self.entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
        self.entries.len()
    }

    fn walk_dir(
        root: &Path,
        dir: &Path,
        depth: usize,
        max_depth: usize,
        out: &mut Vec<DrawerAssetEntry>,
    ) {
        if depth > max_depth {
            return;
        }
        let Ok(read_dir) = fs::read_dir(dir) else {
            return;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || name == "target" || name == "node_modules" || name == "dist"
            {
                continue;
            }
            if path.is_dir() {
                Self::walk_dir(root, &path, depth + 1, max_depth, out);
            } else if path.is_file() {
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                let kind = DrawerAssetKind::from_extension(ext);
                if kind == DrawerAssetKind::Other {
                    continue;
                }
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let size_bytes = entry.metadata().map_or(0, |m| m.len());
                out.push(DrawerAssetEntry {
                    rel_path: rel,
                    display_name: name,
                    kind,
                    size_bytes,
                });
            }
        }
    }

    /// Returns filtered drawer entries matching `self.kind_filter` and `self.search_query`.
    #[must_use]
    pub fn filtered_entries(&self) -> Vec<&DrawerAssetEntry> {
        let q = self.search_query.trim().to_ascii_lowercase();
        self.entries
            .iter()
            .filter(|e| self.kind_filter.is_none_or(|k| e.kind == k))
            .filter(|e| {
                q.is_empty()
                    || e.display_name.to_ascii_lowercase().contains(&q)
                    || e.rel_path.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_drawer_indexes_and_filters_by_kind_and_query() {
        let dir = std::env::temp_dir().join("monorok_drawer_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("scripts")).expect("mkdir");
        fs::write(dir.join("level.mrks"), "scene=test\n").expect("write scene");
        fs::write(dir.join("scripts/hero.luau"), "function on_setup() end\n").expect("write luau");

        let mut drawer = ContentDrawerState::new(&dir);
        assert_eq!(drawer.refresh_index(3), 2);
        drawer.kind_filter = Some(DrawerAssetKind::Script);
        let hits = drawer.filtered_entries();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].display_name, "hero.luau");

        let _ = fs::remove_dir_all(&dir);
    }
}
