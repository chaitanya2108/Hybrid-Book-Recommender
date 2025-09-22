# Summary of Unnamed Data

## Entities

- item (203 k, 3 attributes)
- user (285 k, 0 attributes)
- author (159 k, 1 attributes)

### Entity `item`

- 202,987 instances

#### Attributes

| Name     | Layout |  Type  | Dimension |   Count |     Size |
| :--------| :----: | :----: |---------: |-------: |--------: |
| title    | scalar | string |         - | 112,818 |  3.8 MiB |
| subjects | sparse | float  |   297,315 | 136,572 | 37.6 MiB |
| genres   | sparse | int32  |        10 | 199,953 |  7.7 MiB |

#### Schema

```
item_id: int32
title: string
subjects: list<item: struct<index: int64, value: float>>
  child 0, item: struct<index: int64, value: float>
      child 0, index: int64
      child 1, value: float
genres: list<item: struct<index: int64, value: int32>>
  child 0, item: struct<index: int64, value: int32>
      child 0, index: int64
      child 1, value: int32
  -- field metadata --
  lenskit:names: '["history, historical fiction, biography", "fiction", "' + 131
```

### Entity `user`

- 285,468 instances

#### Schema

```
user_id: int32
```

### Entity `author`

- 159,477 instances

#### Attributes

| Name | Layout |  Type  | Dimension |   Count |    Size |
| :----| :----: | :----: |---------: |-------: |-------: |
| name | scalar | string |         - | 159,475 | 2.8 MiB |

#### Schema

```
author_id: int32
name: string
```

## Relationships

- shelve (34.4 M, 4 attributes, interaction)
- authorship (444 k, 0 attributes)

### Relationship `shelve`

- 34,372,946 records

#### Entities

| Name | Class | Unique Count |
| :----| :---: |------------: |
| user |  user |      285,468 |
| item |  item |      202,987 |

#### Attributes

| Name        | Layout |  Type  | Dimension |      Count |      Size |
| :-----------| :----: | :----: |---------: |----------: |---------: |
| first_time  | scalar | int64  |         - | 34,372,946 | 266.3 MiB |
| last_time   | scalar | int64  |         - | 34,372,946 | 266.3 MiB |
| nactions    | scalar | uint32 |         - | 34,372,946 | 135.2 MiB |
| last_rating | scalar | float  |         - | 13,401,854 | 135.2 MiB |

### Relationship `authorship`

- 444,410 records

#### Entities

| Name   | Class  | Unique Count |
| :------| :----: |------------: |
| item   |  item  |      202,949 |
| author | author |      159,477 |

## Data Tables

| Name       |       Rows |    Bytes |
| :----------|----------: |--------: |
| item       |    202,987 | 49.9 MiB |
| shelve     | 34,372,946 |  1.0 GiB |
| user       |    285,468 |  1.1 MiB |
| author     |    159,477 |  3.4 MiB |
| authorship |    444,410 |  3.5 MiB |
