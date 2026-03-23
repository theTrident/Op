import numpy as np
import struct


def is_in_same_group(a, b, group_size=32768):
    """
    Check if two non-negative integers are in the same group
    
    Parameters:
        a: First non-negative integer
        b: Second non-negative integer
        group_size: Size of the group, default is 32768
        
    Returns:
        True if both numbers are in the same group, False otherwise
        
    Raises:
        ValueError: If inputs are not non-negative integers or group_size is not a positive integer
    """
    # Check if inputs are non-negative integers
    if not (isinstance(a, int) and a >= 0):
        raise ValueError("Parameter a must be a non-negative integer")

    if not (isinstance(b, int) and b >= 0):
        raise ValueError("Parameter b must be a non-negative integer")

    # group_size must be a positive integer
    if not (isinstance(group_size, int) and group_size > 0):
        raise ValueError("group_size must be a positive integer")

    # Calculate the group for a and b
    group_a = a // group_size
    group_b = b // group_size

    # Check if they are in the same group
    return group_a == group_b


def find_largest_divisor(n, max_divisor, mem_unit: int = 16):
    """
    Find the largest divisor of n that is less than or equal to max_divisor.
    
    Args:
        n: The number to find a divisor for
        max_divisor: The upper limit for the divisor
        mem_unit: The step size for decreasing the potential divisor (default: 16)
    
    Returns:
        The largest divisor of n that is <= max_divisor
    """
    assert max_divisor <= n, 'Invalid max_divisor: must be <= n'
    assert n % mem_unit == 0, 'Invalid input n: must be divisible by mem_unit'
    assert max_divisor % mem_unit == 0, 'Invalid max_divisor: must be divisible by mem_unit'

    for i in range(max_divisor, 0, -mem_unit):
        if n % i == 0:
            return i
    # If no divisor found, return 1 (which divides every number)
    return 1


def ceil(m, n, align_enable: bool = False):
    """
    Calculate ceiling division (m/n rounded up to the next integer).
    
    Args:
        m: The numerator (dividend)
        n: The denominator (divisor)
        align_enable: If True, returns the result multiplied by n (aligned to n's multiples)
                     If False, returns just the quotient rounded up
    
    Returns:
        The ceiling of the division result, optionally aligned to multiples of n
    
    Examples:
        ceil(14, 4, align_enable=False) = 4     # 14/4 = 3.5 rounded up to 4
        ceil(14, 4, align_enable=True) = 16     # 4 * 4 = 16 (next multiple of 4 >= 14)
    """
    assert n > 0, "Divisor must be positive"
    if align_enable:
        return (m + (n - 1)) // n * n
    else:
        return (m + (n - 1)) // n


def floor(m, n: int, align_enable: bool = False):
    """
    Calculate floor division (m/n rounded down to the previous integer).
    
    Args:
        m: The numerator (dividend)
        n: The denominator (divisor)
        align_enable: If True, returns the result multiplied by n (aligned to n's multiples)
                     If False, returns just the quotient rounded down
    
    Returns:
        The floor of the division result, optionally aligned to multiples of n
    
    Examples:
        floor(14, 4, align_enable=False) = 3    # 14/4 = 3.5 rounded down to 3
        floor(14, 4, align_enable=True) = 12    # 3 * 4 = 12 (largest multiple of 4 <= 14)
    """
    assert n > 0, "Divisor must be positive"
    if align_enable:
        return m // n * n
    else:
        return m // n


def prod(shape):
    shape_len = len(shape)
    res = 1
    for i in range(0, shape_len, 1):
        res = res * shape[i]
    return res


class BatchTransformer:

    def __init__(self, batch_size=16):
        self.batch_size = batch_size
        self.transform_indices = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
        self.inverse_transform_indices = np.argsort(self.transform_indices)

    def transform_batch(self, batch):
        res = batch.copy()
        for i in range(self.batch_size):
            res[self.transform_indices[i]] = batch[i]
        return res

    def transform_sequence(self, data):
        assert len(data) % self.batch_size == 0, "The length of data should be a multiple of the batch size"

        transformed_data = []
        for i in range(0, len(data), self.batch_size):
            batch = data[i:i + self.batch_size]
            transformed_batch = self.transform_batch(batch)
            transformed_data.extend(transformed_batch)

        return transformed_data


def gen_round_times(heads: list):
    res = []
    for head in heads:
        if head >= 1.0:
            res.append(0)
        else:
            res.append(int(1 // head) - 1)
    return res


def fp32_to_fp8_old(fp, fp8_e_bias, fp_e_len, fp_m_len, fp8_e_len, fp8_m_len):
    fp32_arr = fp.flatten()
    fp8_arr = np.zeros_like(fp32_arr).astype(np.int8)
    for i in range(len(fp.flatten())):
        float_bytes = struct.pack('f', fp32_arr[i])
        int_value = struct.unpack('i', float_bytes)[0]
        fp_s = (int_value >> (fp_m_len + fp_e_len)) & 0x1
        fp_e = (int_value >> fp_m_len) & ((1 << fp_e_len) - 1)
        fp_m = int_value & ((1 << fp_m_len) - 1)
        fp_e_bias = (1 << (fp_e_len - 1)) - 1
        e = fp_e - fp_e_bias + fp8_e_bias
        fp8_e_max = (1 << fp8_e_len) - 1
        if (fp_e == 0):
            fp8_num = 0
        if (e > fp8_e_max or (e == fp8_e_max and (fp_m >> (fp_m_len - fp8_m_len - 1)) == (1 << (fp8_m_len + 1)) - 1)):
            fp8_e = (1 << fp8_e_len) - 1
            fp8_m = (1 << fp8_m_len) - 1
            fp8_num = fp_s << 7 | fp8_e << fp8_m_len | fp8_m
        elif (e < 0):
            fp8_num = 0
        else:
            fp8_e = e
            fp8_m = fp_m >> (fp_m_len - fp8_m_len)
            fp8_num = fp_s << 7 | fp8_e << fp8_m_len | fp8_m
            fp8_num += (fp_m >> (fp_m_len - fp8_m_len - 1)) & 0x1
        fp8_arr[i] = fp8_num
    fp8_arr = fp8_arr.reshape(fp.shape)
    return fp8_arr


def fp32_to_fp8(fp, fp8_e_bias, fp_e_len, fp_m_len, fp8_e_len, fp8_m_len):
    assert fp.dtype == np.float32
    uint_fp = fp.view(np.uint32).flatten()
    fp8 = np.zeros_like(uint_fp).astype(np.int8)
    fp8_e = np.zeros_like(fp8)
    fp8_m = np.zeros_like(fp8)
    fp_s = (uint_fp >> (fp_m_len + fp_e_len)) & 0x1
    fp_e = (uint_fp >> fp_m_len) & ((1 << fp_e_len) - 1)
    fp_m = uint_fp & ((1 << fp_m_len) - 1)
    fp_e_bias = (1 << (fp_e_len - 1)) - 1
    e = fp_e.astype(np.int32) - fp_e_bias + fp8_e_bias
    fp8_e_max = (1 << fp8_e_len) - 1
    overflow_idx = np.union1d(
        np.where(e > fp8_e_max)[0],
        np.intersect1d(np.where(e == fp8_e_max)[0],
                       np.where(fp_m >> (fp_m_len - fp8_m_len - 1) == (1 << (fp8_m_len + 1)) - 1)[0]))
    fp8_e[overflow_idx] = (1 << fp8_e_len) - 1
    fp8_m[overflow_idx] = (1 << fp8_m_len) - 1
    fp8[overflow_idx] = fp_s[overflow_idx] << 7 | fp8_e[overflow_idx] << fp8_m_len | fp8_m[overflow_idx]
    in_scope_idx = np.setdiff1d(
        np.intersect1d(np.where(e <= fp8_e_max)[0],
                       np.where(e >= 0)[0]),
        np.intersect1d(np.where(e == fp8_e_max)[0],
                       np.where(fp_m >> (fp_m_len - fp8_m_len - 1) == (1 << (fp8_m_len + 1)) - 1)[0]))
    fp8_e[in_scope_idx] = e[in_scope_idx]
    fp8_m[in_scope_idx] = fp_m[in_scope_idx] >> (fp_m_len - fp8_m_len)
    fp8[in_scope_idx] = fp_s[in_scope_idx] << 7 | fp8_e[in_scope_idx] << fp8_m_len | fp8_m[in_scope_idx]
    fp8[in_scope_idx] += (fp_m[in_scope_idx] >> (fp_m_len - fp8_m_len - 1)) & 0x1
    fp8 = fp8.reshape(fp.shape)
    return fp8


def fp8_to_fp32_old(fp8, fp8_e_bias, fp_e_len, fp_m_len, fp8_e_len, fp8_m_len):
    fp8_arr = fp8.flatten()
    fp32_arr = np.zeros_like(fp8_arr).astype(np.float32)
    for i in range(len(fp8.flatten())):
        fp8_s = (fp8_arr[i] >> (fp8_m_len + fp8_e_len)) & 0x1
        fp8_e = (fp8_arr[i] >> fp8_m_len) & ((1 << fp8_e_len) - 1)
        fp8_m = fp8_arr[i] & ((1 << fp8_m_len) - 1)
        fp_e_bias = (1 << (fp_e_len - 1)) - 1
        e = fp8_e - fp8_e_bias + fp_e_bias
        fp_e_max = (1 << fp_e_len) - 1
        if (fp8_arr[i] == 0):
            fp32_num = 0.0
            fp32_arr[i] = fp32_num
            continue
        if (e >= fp_e_max):
            fp_e = (1 << fp_e_len) - 1
            fp_m = (1 << fp_m_len) - 1
        elif (e < 1):
            fp32_num = 0.0
        else:
            fp_e = e
            fp_m = (fp8_m / (2**fp8_m_len))
            sign = 1 if fp8_s == 0 else -1
            fp32_num = sign * (2.0**(fp8_e - fp8_e_bias)) * (1.0 + fp_m)
        fp32_arr[i] = fp32_num
    fp32_arr = fp32_arr.reshape(fp8.shape)
    return fp32_arr


def fp8_to_fp32(fp8, fp8_e_bias, fp_e_len, fp_m_len, fp8_e_len, fp8_m_len):
    assert fp8.dtype == np.int8 or fp8.dtype == np.uint8
    ori_shape = fp8.shape
    fp8 = fp8.astype(np.int32).flatten()
    fp32 = np.zeros_like(fp8).astype(np.uint32)
    fp32_e = np.zeros_like(fp32)
    fp32_m = np.zeros_like(fp32)
    fp8_s = (fp8 >> (fp8_m_len + fp8_e_len)) & 0x1
    fp8_e = (fp8 >> fp8_m_len) & ((1 << fp8_e_len) - 1)
    fp8_m = fp8 & ((1 << fp8_m_len) - 1)
    fp_e_bias = (1 << (fp_e_len - 1)) - 1
    e = fp8_e - fp8_e_bias + fp_e_bias
    fp_e_max = (1 << fp_e_len) - 1
    overflow_idx = np.where(e >= fp_e_max)[0]
    fp32_e[overflow_idx] = (1 << fp_e_len) - 1
    fp32_m[overflow_idx] = (1 << fp_m_len) - 1
    fp32[overflow_idx] = fp8_s[overflow_idx] << (fp_m_len + fp_e_len) | fp32_e[overflow_idx] << fp_m_len | fp32_m[overflow_idx]
    in_scope_idx = np.intersect1d(np.where(e < fp_e_max)[0], np.where(e > 0)[0])
    fp32_e[in_scope_idx] = e[in_scope_idx]
    fp32_m[in_scope_idx] = fp8_m[in_scope_idx] << (fp_m_len - fp8_m_len)
    fp32[in_scope_idx] = fp8_s[in_scope_idx] << (fp_m_len + fp_e_len) | fp32_e[in_scope_idx] << fp_m_len | fp32_m[in_scope_idx]
    zero_idx = np.where(fp8 == 0)[0]
    fp32[zero_idx] = 0
    fp32 = fp32.reshape(ori_shape).view(np.float32)
    return fp32


def partition_integer(var, operator_unit, partition):
    """
    Partitions a positive integer `var` into `partition` parts, each a multiple of `operator_unit`.

    Args:
        var: A positive integer to be partitioned.
        operator_unit: A positive integer representing the granularity of the partitions.
        partition: A positive integer representing the number of partitions.

    Returns:
        A list containing the partitioned values, sorted in descending order.
        Raises AssertionError if the conditions cannot be met.

    Raises:
        AssertionError: If input parameters are invalid or the partitioning cannot be done
                        according to the specified granularity.
    """

    if var <= 0 or operator_unit <= 0 or partition <= 0:
        raise AssertionError("Input parameters must be positive integers")

    if var < partition * operator_unit:
        raise AssertionError("var is too small to meet the partitioning requirements.")

    base_value = (var // partition // operator_unit) * operator_unit  # Calculate the base value, directly as a multiple of operator_unit
    remainder = var - base_value * partition  # Calculate the remaining value for distribution

    result = [base_value] * partition

    for i in range(remainder // operator_unit):
        result[i] += operator_unit

    remainder %= operator_unit

    if remainder != 0:
        raise AssertionError("Cannot fully partition according to the granularity, there are indivisible remainders")

    result.sort(reverse=True)
    return result


def create_padding_masked_array(valid_length, total_length):
    """
    Creates a NumPy ndarray with shape (1, total_length), where the first valid_length elements are 0, and the rest are -inf.

    Args:
        valid_length: The number of valid elements (to be set to 0).
        total_length: The total length of the array.

    Returns:
        A NumPy ndarray with shape (1, total_length).
        Raises ValueError if input arguments are invalid (e.g., valid_length > total_length or negative lengths).
        Raises TypeError if input arguments are not integers.
    """

    # Check input types
    if not isinstance(valid_length, int) or not isinstance(total_length, int):
        raise TypeError("valid_length and total_length must be integers")

    # Check input values
    if valid_length < 0 or total_length < 0:
        raise ValueError("valid_length and total_length must be non-negative")
    if valid_length > total_length:
        raise ValueError("valid_length cannot be greater than total_length")

    masked_array = np.full((1, total_length), -np.inf).astype(np.float16)  # Initialize all elements to negative infinity
    masked_array[0, :valid_length] = 0  # Set the first valid_length elements to 0
    return masked_array


def create_random_masked_array(size):
    """
    Creates a NumPy ndarray with shape (1, size), where the elements should be -inf or zero.

    Args:
        size: The number of elements

    Returns:
        A NumPy ndarray with shape (1, total_length).
    """

    array = np.random.rand(1, size).astype(np.float16)
    array = np.where(array > 0.5, -np.inf, 0).astype(np.float16)
    return array


if __name__ == "__main__":
    # a = np.random.uniform(-10, 10, (128*1024*1024,)).astype(np.float32)
    # res_a = fp32_to_fp8_old(a, 5, 8, 23, 3, 4)
    # res_b = fp32_to_fp8(a, 5, 8, 23, 3, 4)
    a = np.random.uniform(-128, 127, (1 * 1024,)).astype(np.int8)
    res_a = fp8_to_fp32_old(a, 7, 8, 23, 4, 3)
    res_b = fp8_to_fp32(a, 7, 8, 23, 4, 3)
    diff = res_a - res_b
    print(np.min(diff), np.max(diff))
