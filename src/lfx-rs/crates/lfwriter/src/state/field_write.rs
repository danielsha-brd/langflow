//! Read and apply the pending field changes of a node.

use std::borrow::Cow;

use lfwriter_types::data_structures::path_tree::Node;
use lfwriter_types::data_structures::write_tree::{RootNode, WriteError, WriteNode};

use crate::flow::list::{ListIndex, find_item, remove_item};
use crate::flow::model::{FLOW_MODEL, KeyedList};
use crate::flow::path::{Path, Segment};
use crate::json::FlowValue;
use crate::op::operation::Change;
use crate::state::Lists;
use crate::violation::error::Result;

pub(crate) type PathWrites = RootNode<Segment>;
type FieldTree = Node<Segment, WriteNode<Segment>>;

/// An array assigned earlier in the batch holds its own items.
/// Edit those items in place. All other writes go into the tree.
pub(crate) fn write_field(
    writes: &mut PathWrites,
    path: &[Segment],
    change: Change,
    in_write: bool,
) -> Result<(), WriteError> {
    let (key, parent) = path.split_last().ok_or(WriteError::EmptyPath)?;
    if in_write && let Some((length, items)) = writes.array_on_path_mut(parent) {
        let Some(Segment::Item(item)) = path.get(length) else {
            return Err(WriteError::UnderValue);
        };
        let keyed = FLOW_MODEL.listed_at(&path[..length]);
        if length == parent.len() {
            write_item(items, keyed, item, change);
            return Ok(());
        }
        let index = find_item(keyed, items, item).ok_or(WriteError::NoSuchPath)?;
        let value =
            descend_mut(&mut items[index], parent, length + 1).ok_or(WriteError::NoSuchPath)?;
        FieldWriter { lists: None }.make_write(value, key, parent, change);
        return Ok(());
    }
    match change {
        Change::Set(value) => writes.set(path, value),
        Change::Delete => writes.delete(path),
    }
}

/// Build only the object that a read or a commit needs.
fn object_value(node: &FieldTree) -> FlowValue {
    let entries = node.iter_children().map(|(segment, child)| {
        let Segment::Key(key) = segment else {
            unreachable!("an object holds string keys");
        };
        let value = match child {
            WriteNode::SetValue(value) => value.clone(),
            WriteNode::SetChildren(children) => object_value(children),
            WriteNode::PatchChildren(_) | WriteNode::Delete => {
                unreachable!("a replacement contains only values")
            }
        };
        (key.clone(), value)
    });
    FlowValue::Object(entries.collect())
}

/// Follow a path inside a replacement without building the whole object.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FieldRef<'v> {
    Value(&'v FlowValue),
    Object(&'v FieldTree),
}

impl<'v> FieldRef<'v> {
    fn replacement(write: &'v WriteNode<Segment>) -> Self {
        match write {
            WriteNode::SetValue(value) => Self::Value(value),
            WriteNode::SetChildren(children) => Self::Object(children),
            WriteNode::PatchChildren(_) | WriteNode::Delete => {
                unreachable!("a replacement contains only values")
            }
        }
    }

    pub(crate) fn is_object(self) -> bool {
        match self {
            Self::Value(value) => value.is_object(),
            Self::Object(_) => true,
        }
    }

    pub(crate) fn as_array(self) -> Option<&'v [FlowValue]> {
        match self {
            Self::Value(value) => value.as_array(),
            Self::Object(_) => None,
        }
    }

    pub(crate) fn child(self, parent_path: &[Segment], segment: &Segment) -> Option<Self> {
        match (self, segment) {
            (Self::Object(node), Segment::Key(_)) => node.child(segment).map(Self::replacement),
            (Self::Value(value), Segment::Key(key)) => value.as_object()?.get(key).map(Self::Value),
            (_, Segment::Item(key)) => {
                let items = self.as_array()?;
                find_item(FLOW_MODEL.listed_at(parent_path), items, key)
                    .map(|index| Self::Value(&items[index]))
            }
        }
    }
}

/// What [`read_through`] found along a path.
#[derive(Debug)]
pub(crate) struct ReadThrough<'v> {
    /// The value at the path, or where and why the path ends
    /// early.
    pub found: std::result::Result<FieldRef<'v>, Missing>,
    /// What holds the value read last.
    pub holder: Holder<'v>,
}

/// The first segment of a path that has no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Missing {
    /// The index of the segment.
    pub at: usize,
    pub kind: MissingKind,
}

/// Why a segment has no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MissingKind {
    /// The value never had it. Example: key `b` of `{"a": 1}`.
    Absent,
    /// The batch removed it with a [`WriteNode::Delete`].
    Removed,
}

/// What holds the value that [`read_through`] read last.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Holder<'v> {
    /// The node. `writes` is its pending patch when the patch
    /// reaches this path.
    Node { writes: Option<&'v FieldTree> },
    /// The batch's write at the first `path_len` segments of
    /// the path. Example: a write at `["t", "a"]` holds
    /// `["t", "a", "value"]` with `path_len` 2.
    Write { path_len: usize },
}

/// Follow `path` in `node` through `writes`, the batch's writes
/// to the node. Every read of a node during a batch goes
/// through here.
///
/// At each segment, a write in the tree holds the value from
/// then on. Otherwise `step(value, index, in_write)` reads
/// `path[index]` under `value`. `in_write` is true inside a
/// write's value, whose lists have no index. Writes below the
/// path are not made. [`read`] makes them in a copy.
///
/// # Errors
///
/// `step` fails.
pub(crate) fn read_through<'v>(
    node: &'v FlowValue,
    writes: Option<&'v PathWrites>,
    path: &[Segment],
    mut step: impl FnMut(FieldRef<'v>, usize, bool) -> Result<Option<FieldRef<'v>>>,
) -> Result<ReadThrough<'v>> {
    let mut value = FieldRef::Value(node);
    let mut holder = Holder::Node {
        writes: writes.map(PathWrites::as_node),
    };
    for (index, segment) in path.iter().enumerate() {
        if let Holder::Node {
            writes: Some(branch),
        } = holder
        {
            match branch.child(segment) {
                Some(WriteNode::PatchChildren(children)) => {
                    holder = Holder::Node {
                        writes: Some(children),
                    };
                }
                None => holder = Holder::Node { writes: None },
                Some(WriteNode::Delete) => {
                    return Ok(ReadThrough {
                        found: Err(Missing {
                            at: index,
                            kind: MissingKind::Removed,
                        }),
                        holder: Holder::Write {
                            path_len: index + 1,
                        },
                    });
                }
                Some(write) => {
                    holder = Holder::Write {
                        path_len: index + 1,
                    };
                    value = FieldRef::replacement(write);
                    continue;
                }
            }
        }
        let in_write = matches!(holder, Holder::Write { .. });
        let Some(next) = step(value, index, in_write)? else {
            return Ok(ReadThrough {
                found: Err(Missing {
                    at: index,
                    kind: MissingKind::Absent,
                }),
                holder,
            });
        };
        value = next;
    }
    Ok(ReadThrough {
        found: Ok(value),
        holder,
    })
}

/// The value at `path` of `node`, with every write under it.
/// When writes are below `path`, it is a copy with those writes
/// made.
///
/// # Errors
///
/// `step` fails.
pub(crate) fn read<'v>(
    node: &'v FlowValue,
    writes: Option<&'v PathWrites>,
    path: &[Segment],
    step: impl FnMut(FieldRef<'v>, usize, bool) -> Result<Option<FieldRef<'v>>>,
) -> Result<Option<Cow<'v, FlowValue>>> {
    let reached = read_through(node, writes, path, step)?;
    let Ok(value) = reached.found else {
        return Ok(None);
    };
    let value = match value {
        FieldRef::Object(object) => return Ok(Some(Cow::Owned(object_value(object)))),
        FieldRef::Value(value) => value,
    };
    let Holder::Node {
        writes: Some(branch),
    } = reached.holder
    else {
        return Ok(Some(Cow::Borrowed(value)));
    };
    let mut copy = value.clone();
    FieldWriter { lists: None }.make_writes(&mut copy, branch.clone(), &mut path.to_vec());
    Ok(Some(Cow::Owned(copy)))
}

/// The value at `path[start..]` under `value`, the value at
/// `path[..start]`, to change it. An item is found by reading
/// every item of the list.
fn descend_mut<'v>(
    mut value: &'v mut FlowValue,
    path: &[Segment],
    start: usize,
) -> Option<&'v mut FlowValue> {
    for (index, segment) in path.iter().enumerate().skip(start) {
        value = child_mut(value, &path[..index], segment, None)?;
    }
    Some(value)
}

/// The value one `segment` under `value`, which is at
/// `parent_path`, to change it. An item is found through
/// `index`, the list's index, or else by reading every item.
fn child_mut<'v>(
    value: &'v mut FlowValue,
    parent_path: &[Segment],
    segment: &Segment,
    index: Option<&mut ListIndex>,
) -> Option<&'v mut FlowValue> {
    match segment {
        Segment::Key(key) => value.as_object_mut()?.get_mut(key),
        Segment::Item(key) => {
            let items = value.as_array_mut()?;
            let item_index = match index {
                Some(index) => index.item_index(key),
                None => find_item(FLOW_MODEL.listed_at(parent_path), items, key),
            }?;
            Some(&mut items[item_index])
        }
    }
}

/// Apply a subtree at `path`, updating any stored list indexes.
pub(crate) fn make_writes(
    value: &mut FlowValue,
    writes: PathWrites,
    path: &mut Path,
    lists: Option<(&mut Lists, &str)>,
) {
    FieldWriter { lists }.make_writes(value, writes.into_node(), path);
}

struct FieldWriter<'a> {
    lists: Option<(&'a mut Lists, &'a str)>,
}

impl FieldWriter<'_> {
    fn index(&mut self, path: &[Segment]) -> Option<&mut ListIndex> {
        let (lists, id) = self.lists.as_mut()?;
        lists.built(id, path)
    }

    /// [`make_writes`] in the node. A list with a built index
    /// finds its items through the index, and the index follows
    /// the writes.
    fn make_writes(&mut self, value: &mut FlowValue, writes: FieldTree, path: &mut Path) {
        for (segment, child) in writes.into_children() {
            let child = match child {
                WriteNode::PatchChildren(children) => children,
                WriteNode::SetValue(set) => {
                    self.make_write(value, &segment, path, Change::Set(set));
                    continue;
                }
                WriteNode::SetChildren(children) => {
                    self.make_write(value, &segment, path, Change::Set(object_value(&children)));
                    continue;
                }
                WriteNode::Delete => {
                    self.make_write(value, &segment, path, Change::Delete);
                    continue;
                }
            };
            let index = if matches!(segment, Segment::Item(_)) {
                self.index(path)
            } else {
                None
            };
            let indexed = index.is_some();
            let next = child_mut(value, path, &segment, index)
                .expect("the value under a written path exists");
            let keyed = FLOW_MODEL.listed_at(path);
            let had_position = indexed && keyed.has_position(next);
            path.push(segment);
            self.make_writes(next, child, path);
            let segment = path.pop().expect("the segment was pushed above");

            // The parser refuses a write that changes an item's
            // key. A write can change a row's position.
            let Segment::Item(key) = segment else {
                continue;
            };
            let Some(index) = self.index(path) else {
                continue;
            };
            debug_assert_eq!(
                keyed.key_of(next),
                Some(key.as_str()),
                "the item keeps its key"
            );
            index.position_changed(had_position, keyed.has_position(next));
        }
    }

    /// [`make_write`] in the node. The indexes follow the
    /// write.
    fn make_write(
        &mut self,
        parent: &mut FlowValue,
        segment: &Segment,
        parent_path: &[Segment],
        write: Change,
    ) {
        match segment {
            Segment::Key(key) => {
                // The write replaces or removes the lists under
                // its path.
                if let Some((lists, id)) = &mut self.lists {
                    lists.forget_under(id, parent_path, key);
                }
                let object = parent
                    .as_object_mut()
                    .expect("an object key's parent is an object");
                match write {
                    Change::Set(value) => {
                        object.insert(key.clone(), value);
                    }
                    Change::Delete => {
                        object.remove(key);
                    }
                }
            }
            Segment::Item(key) => {
                let keyed = FLOW_MODEL.listed_at(parent_path);
                let items = parent.as_vec_mut().expect("a list item's parent is a list");
                let Some(index) = self.index(parent_path) else {
                    write_item(items, keyed, key, write);
                    return;
                };
                match write {
                    Change::Set(value) => {
                        // The parser refuses an item with
                        // another key.
                        debug_assert_eq!(keyed.key_of(&value), Some(key.as_str()));
                        match index.item_index(key) {
                            Some(item_index) => index.replace(items, item_index, value),
                            None => index.add(items, key, value),
                        }
                    }
                    Change::Delete => {
                        index.remove(items, key);
                    }
                }
            }
        }
    }
}

fn write_item(items: &mut Vec<FlowValue>, keyed: &KeyedList, key: &str, write: Change) {
    match (write, find_item(keyed, items, key)) {
        (Change::Set(value), Some(item_index)) => items[item_index] = value,
        (Change::Set(value), None) => items.push(value),
        (Change::Delete, Some(item_index)) => {
            remove_item(keyed, items, item_index);
        }
        (Change::Delete, None) => {}
    }
}

#[cfg(test)]
mod tests {
    use crate::flow_value;

    use super::*;

    fn path(keys: &[&str]) -> Path {
        keys.iter().map(|key| Segment::Key((*key).into())).collect()
    }

    fn scan<'v>(
        at: &[Segment],
    ) -> impl FnMut(FieldRef<'v>, usize, bool) -> Result<Option<FieldRef<'v>>> {
        move |value, index, _| Ok(value.child(&at[..index], &at[index]))
    }

    #[test]
    fn dropping_a_branched_write_keeps_other_writes_and_original_values() {
        let mut writes = PathWrites::default();
        let a = vec![Segment::Key("t".into()), Segment::Key("a".into())];
        let b = vec![Segment::Key("t".into()), Segment::Key("b".into())];
        writes.set(&a, crate::flow_value!(1i64)).unwrap();
        writes.set(&b, crate::flow_value!(2i64)).unwrap();
        writes.drop_write(&a);
        let mut value = crate::flow_value!({"t":{"a":0i64}});
        make_writes(&mut value, writes, &mut Vec::new(), None);
        assert_eq!(value, crate::flow_value!({"t":{"a":0i64,"b":2i64}}));
    }

    #[test]
    fn a_patch_keeps_siblings_and_a_replacement_hides_them_on_read_and_commit() {
        let mut node = flow_value!({"position": {"x": 10i64, "y": 20i64}});
        let mut writes = PathWrites::default();
        let position = path(&["position"]);
        let x = path(&["position", "x"]);
        let y = path(&["position", "y"]);
        writes.set(&x, flow_value!(30i64)).unwrap();
        assert_eq!(
            *read(&node, Some(&writes), &y, scan(&y)).unwrap().unwrap(),
            flow_value!(20i64)
        );

        writes.set(&position, flow_value!({"x": 30i64})).unwrap();
        assert!(read(&node, Some(&writes), &y, scan(&y)).unwrap().is_none());
        assert!(matches!(
            read(&node, Some(&writes), &x, scan(&x)).unwrap(),
            Some(Cow::Borrowed(_))
        ));
        writes.set(&x, flow_value!(40i64)).unwrap();
        let staged = read(&node, Some(&writes), &[], scan(&[]))
            .unwrap()
            .unwrap()
            .into_owned();
        assert_eq!(staged, flow_value!({"position": {"x": 40i64}}));
        make_writes(&mut node, writes, &mut Vec::new(), None);
        assert_eq!(node, staged);
    }

    #[test]
    fn a_write_at_an_ancestor_path_replaces_the_writes_below_it() {
        let mut writes = PathWrites::default();
        writes
            .set(&path(&["t", "a", "value"]), flow_value!(1i64))
            .unwrap();
        writes.set(&path(&["t", "b"]), flow_value!({})).unwrap();
        writes
            .set(&path(&["t", "a"]), flow_value!({"value": 2i64}))
            .unwrap();
        let node = flow_value!({"t": {"a": {"old": 0i64}}});
        let at = path(&["t", "a"]);
        let write = read(&node, Some(&writes), &at, scan(&at)).unwrap().unwrap();
        assert_eq!(*write, flow_value!({"value": 2i64}));

        writes.delete(&path(&["t", "a", "value"])).unwrap();
        let mut node = node;
        make_writes(&mut node, writes, &mut Vec::new(), None);
        assert_eq!(node, flow_value!({"t": {"a": {}, "b": {}}}));
    }

    #[test]
    fn a_dropped_write_takes_the_tree_nodes_it_leaves_empty() {
        let mut writes = PathWrites::default();
        writes
            .set(&path(&["t", "a", "value"]), flow_value!(1i64))
            .unwrap();
        writes.drop_write(&path(&["t", "a", "value"]));
        assert!(writes.is_empty());
    }

    #[test]
    fn path_siblings_keep_order_and_distinguish_segment_kinds() {
        use std::slice::from_ref;

        let key = Segment::Key("row".into());
        let item = Segment::Item("row".into());
        let mut writes = PathWrites::default();
        writes.set(from_ref(&key), flow_value!(1i64)).unwrap();
        writes.set(from_ref(&item), flow_value!(2i64)).unwrap();
        writes.drop_write(from_ref(&key));
        assert!(writes.as_node().child(&key).is_none());
        assert!(
            matches!(writes.as_node().child(&item), Some(WriteNode::SetValue(value)) if *value == flow_value!(2i64))
        );
        writes.set(from_ref(&key), flow_value!(3i64)).unwrap();
        assert_eq!(
            writes
                .into_node()
                .into_children()
                .map(|(segment, _)| segment)
                .collect::<Vec<_>>(),
            [item, key],
        );
    }

    #[test]
    fn a_read_of_a_value_with_writes_below_it_makes_them_in_a_copy() {
        let node = flow_value!({"t": {"a": {"value": 1i64, "info": "x"}, "b": 2i64}});
        let mut writes = PathWrites::default();
        writes
            .set(&path(&["t", "a", "value"]), flow_value!(5i64))
            .unwrap();
        writes.set(&path(&["t", "c"]), flow_value!(3i64)).unwrap();
        writes.delete(&path(&["t", "b"])).unwrap();
        let at = path(&["t"]);
        let read = read(&node, Some(&writes), &at, scan(&at)).unwrap().unwrap();
        assert!(matches!(read, Cow::Owned(_)));
        assert_eq!(
            *read,
            flow_value!({"a": {"value": 5i64, "info": "x"}, "c": 3i64})
        );
        let table = node.as_object().unwrap()["t"].as_object().unwrap();
        assert_eq!(table["a"].as_object().unwrap()["value"], flow_value!(1i64));
        let removed = path(&["t", "b", "x"]);
        let reached = read_through(&node, Some(&writes), &removed, scan(&removed)).unwrap();
        assert_eq!(
            reached.found.err(),
            Some(Missing {
                at: 1,
                kind: MissingKind::Removed
            })
        );
    }
}
