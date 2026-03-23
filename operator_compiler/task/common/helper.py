class ListDictWrapper:
    """
  A wrapper class that accepts attributes first, then variable arguments,
  and converts them to list internally. Slicing returns plain lists.
  """

    def __init__(self, attributes, *args):
        """
      Initialize the wrapper
      
      Args:
          attributes: Dictionary of attributes
          *args: Variable arguments that will be converted to list
      """
        self.data_dict = dict(attributes) if attributes else {}
        self.data_list = list(args)  # Convert variable arguments to list

        # Create a unified index view: list elements first, then dictionary values
        self.data = self.data_list + list(self.data_dict.values())

    def __len__(self):
        """Return total number of elements"""
        return len(self.data)

    def __getitem__(self, index):
        """
      Support index access and slicing
      
      Args:
          index: Can be integer index, slice object, or dictionary key
          
      Returns:
          - For slice: plain list
          - For integer index: single element
          - For dictionary key: dictionary value
      """
        if isinstance(index, slice):
            # Slice access - return plain list directly
            return self.data[index]

        elif isinstance(index, int):
            # Integer index access
            if index < 0:
                index += len(self.data)
            if 0 <= index < len(self.data):
                return self.data[index]
            else:
                raise IndexError("Index out of range")
        elif index in self.data_dict:
            # Dictionary key access
            return self.data_dict[index]
        else:
            raise KeyError(f"Key '{index}' not found")

    def __setitem__(self, index, value):
        """Support index assignment and slice assignment"""
        if isinstance(index, slice):
            # Slice assignment
            start, stop, step = index.indices(len(self.data))

            # Convert value to list if it's not already
            if not isinstance(value, (list, tuple)):
                value = [value]

            # Handle slice assignment for the unified data
            indices = list(range(start, stop, step))

            if len(indices) != len(value):
                raise ValueError(f"attempt to assign sequence of size {len(value)} "
                                 f"to extended slice of size {len(indices)}")

            # Update the corresponding parts
            for i, val in zip(indices, value):
                if i < len(self.data_list):
                    # Update list part
                    self.data_list[i] = val
                else:
                    # Update dict part
                    dict_index = i - len(self.data_list)
                    dict_keys = list(self.data_dict.keys())
                    if dict_index < len(dict_keys):
                        key = dict_keys[dict_index]
                        self.data_dict[key] = val

            # Update unified data view
            self._update_data()

        elif isinstance(index, int):
            if index < 0:
                index += len(self.data)
            if 0 <= index < len(self.data_list):
                # Modify list part
                self.data_list[index] = value
                self.data[index] = value
            elif len(self.data_list) <= index < len(self.data):
                # Modify dictionary part (find corresponding key through index)
                dict_index = index - len(self.data_list)
                dict_keys = list(self.data_dict.keys())
                key = dict_keys[dict_index]
                self.data_dict[key] = value
                self.data[index] = value
            else:
                raise IndexError("Index out of range")
        elif index in self.data_dict:
            # Dictionary key assignment
            self.data_dict[index] = value
            # Update unified data view
            self._update_data()
        else:
            # Add new dictionary key
            self.data_dict[index] = value
            self._update_data()

    def __iter__(self):
        """Support iteration"""
        return iter(self.data)

    def __contains__(self, item):
        """Support 'in' operator"""
        return item in self.data or item in self.data_dict

    def __str__(self):
        """String representation"""
        return f"ListDictWrapper(list={self.data_list}, attributes={self.data_dict})"

    def __repr__(self):
        """Detailed string representation"""
        return self.__str__()

    def _update_data(self):
        """Update unified data view"""
        self.data = self.data_list + list(self.data_dict.values())

    def append(self, item):
        """Add element to list part"""
        self.data_list.append(item)
        self._update_data()

    def extend(self, items):
        """Extend list part"""
        self.data_list.extend(items)
        self._update_data()

    def update(self, other_dict):
        """Update attributes part"""
        self.data_dict.update(other_dict)
        self._update_data()

    def get_list(self):
        """Get copy of list part"""
        return self.data_list.copy()

    def get_attributes(self):
        """Get copy of attributes part"""
        return self.data_dict.copy()

    def keys(self):
        """Get attribute keys"""
        return self.data_dict.keys()

    def values(self):
        """Get all values (list + attribute values)"""
        return self.data

    def items(self):
        """Get attribute key-value pairs"""
        return self.data_dict.items()

    def add_attribute(self, key, value):
        """Add a new attribute"""
        self.data_dict[key] = value
        self._update_data()

    def remove_attribute(self, key):
        """Remove an attribute"""
        if key in self.data_dict:
            del self.data_dict[key]
            self._update_data()
        else:
            raise KeyError(f"Attribute '{key}' not found")
