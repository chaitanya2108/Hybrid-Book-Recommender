# Summary of Unnamed Data

## Entities

- item (184 k, 3 attributes)
- user (257 k, 0 attributes)
- author (149 k, 1 attributes)

### Entity `item`

- 183,626 instances

#### Attributes

| Name     | Layout |  Type  | Dimension |   Count |     Size |
| :--------| :----: | :----: |---------: |-------: |--------: |
| title    | scalar | string |         - | 106,197 |  3.5 MiB |
| subjects | sparse | float  |   297,315 | 124,022 | 35.1 MiB |
| genres   | sparse | int32  |        10 | 180,613 |  7.0 MiB |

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

- 257,107 instances

#### Schema

```
user_id: int32
```

### Entity `author`

- 148,902 instances

#### Attributes

| Name | Layout |  Type  | Dimension |   Count |    Size |
| :----| :----: | :----: |---------: |-------: |-------: |
| name | scalar | string |         - | 148,899 | 2.6 MiB |

#### Schema

```
author_id: int32
name: string
```

## Relationships

- shelve (30.3 M, 4 attributes, interaction)
- authorship (405 k, 0 attributes)

### Relationship `shelve`

- 30,280,041 records

#### Entities

| Name | Class | Unique Count |
| :----| :---: |------------: |
| user |  user |      257,107 |
| item |  item |      183,626 |

#### Attributes

| Name        | Layout |  Type  | Dimension |      Count |      Size |
| :-----------| :----: | :----: |---------: |----------: |---------: |
| first_time  | scalar | int64  |         - | 30,280,041 | 234.6 MiB |
| last_time   | scalar | int64  |         - | 30,280,041 | 234.6 MiB |
| nactions    | scalar | uint32 |         - | 30,280,041 | 119.1 MiB |
| last_rating | scalar | float  |         - | 12,935,533 | 119.1 MiB |

### Relationship `authorship`

- 404,957 records

#### Entities

| Name   | Class  | Unique Count |
| :------| :----: |------------: |
| item   |  item  |      183,602 |
| author | author |      148,902 |

## Data Tables

| Name       |       Rows |      Bytes |
| :----------|----------: |----------: |
| item       |    183,626 |   46.4 MiB |
| shelve     | 30,280,041 |  945.7 MiB |
| user       |    257,107 | 1004.3 KiB |
| author     |    148,902 |    3.1 MiB |
| authorship |    404,957 |    3.2 MiB |
