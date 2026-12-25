// SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
// SPDX-License-Identifier: Apache-2.0

// `_pybind_bindings.symbolic_dag`: the size DAG of `ultrasim.frontend.symbolic`
// and its evaluation over a symbol domain. `symbolic.py` states the contract;
// this file holds the nodes, their interning and the domain values a domain
// evaluates.
//
// A node is shared: a Python handle, a parent node and a domain's memo each
// hold it, and it dies with the last of them. The intern table only points at a
// living node, so the same operation on the same operands is that node for as
// long as it lives.
//
// A node's domain values are its value at every T of a domain: int64, double
// or bool, or mixed, with a type tag a value, when an operation takes an int at
// one T and a float at another. Every value follows Python's arithmetic. Domain
// values whose ints leave int64 are computed again as Python objects with
// Python's own functions, and so are all domain values computed from them, so
// that every value equals Python's at every T.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

enum class Op : uint8_t {
  symbol,
  add,
  sub,
  mul,
  floordiv,
  mod,
  truediv,
  neg,
  lt,
  le,
  gt,
  ge,
  eq,
  ne,
  pow,
  bit_and,
  bit_or,
  logical_not,
  absolute,
  to_float,
  floor,
  ceil,
  to_int,
  minimum,
  maximum,
  where,
};

struct OpSpelling {
  const char* name;
  const char* infix;  // nullptr: spelled as a call
  int arity;
};

constexpr OpSpelling op_spellings[] = {
    {"T", nullptr, 0},    {"add", "+", 2},       {"sub", "-", 2},
    {"mul", "*", 2},      {"floordiv", "//", 2}, {"mod", "%", 2},
    {"truediv", "/", 2},  {"neg", nullptr, 1},   {"lt", "<", 2},
    {"le", "<=", 2},      {"gt", ">", 2},        {"ge", ">=", 2},
    {"eq", "==", 2},      {"ne", "!=", 2},       {"pow", "**", 2},
    {"and", "&", 2},      {"or", "|", 2},        {"not", nullptr, 1},
    {"abs", nullptr, 1},  {"float", nullptr, 1}, {"floor", nullptr, 1},
    {"ceil", nullptr, 1}, {"int", nullptr, 1},   {"min", nullptr, 2},
    {"max", nullptr, 2},  {"where", nullptr, 3},
};

const OpSpelling& spelling_at(Op op) {
  return op_spellings[static_cast<int>(op)];
}

// An error Python raises with its own type.
struct PythonError : std::runtime_error {
  PyObject* type;
  PythonError(PyObject* error_type, const std::string& message)
      : std::runtime_error(message), type(error_type) {}
};

// An int that leaves int64: never an error Python sees, but the sign to
// compute the domain values again as Python objects.
struct Int64Overflow {};

[[noreturn]] void raise_overflow() { throw Int64Overflow{}; }

[[noreturn]] void raise_zero_division(const char* message) {
  throw PythonError(PyExc_ZeroDivisionError, message);
}

// ---------------------------------------------------------------------------------------------
// Scalars: one value of Python type int, bool or float.

enum class Tag : uint8_t { integer, boolean, real };

// How a node's values over a domain are stored, and the kind of a constant
// operand: `object` holds Python's own numbers, a constant past int64 among
// them.
enum class Kind : uint8_t { integer, boolean, real, mixed, object };

Kind kind_for_tag(Tag tag) {
  return tag == Tag::integer   ? Kind::integer
         : tag == Tag::boolean ? Kind::boolean
                               : Kind::real;
}

struct Scalar {
  Tag tag = Tag::integer;
  int64_t i = 0;   // integer, boolean
  double f = 0.0;  // real
};

Scalar integer_scalar(int64_t value) { return {Tag::integer, value, 0.0}; }
Scalar boolean_scalar(bool value) { return {Tag::boolean, value ? 1 : 0, 0.0}; }
Scalar real_scalar(double value) { return {Tag::real, 0, value}; }

bool is_integral(const Scalar& value) { return value.tag != Tag::real; }
bool truth(const Scalar& value) {
  return value.tag == Tag::real ? value.f != 0.0 : value.i != 0;
}
double as_real(const Scalar& value) {
  return value.tag == Tag::real ? value.f : static_cast<double>(value.i);
}

py::object scalar_object(const Scalar& value) {
  switch (value.tag) {
    case Tag::integer:
      return py::reinterpret_steal<py::object>(PyLong_FromLongLong(value.i));
    case Tag::boolean:
      return py::bool_(value.i != 0);
    case Tag::real:
      break;
  }
  return py::reinterpret_steal<py::object>(PyFloat_FromDouble(value.f));
}

constexpr double two_to_63 = 9223372036854775808.0;

// The order of an int and a float, exactly as Python compares them: -1, 0, 1,
// or 2 when the float is NaN.
int compare_integer_real(int64_t left, double right) {
  if (std::isnan(right)) return 2;
  if (right >= two_to_63) return -1;
  if (right < -two_to_63) return 1;
  const double right_floor = std::floor(right);
  const int64_t right_integer = static_cast<int64_t>(right_floor);
  if (left < right_integer) return -1;
  if (left > right_integer) return 1;
  return right > right_floor ? -1 : 0;
}

int compare_reals(double left, double right) {
  if (std::isnan(left) || std::isnan(right)) return 2;
  return left < right ? -1 : (left > right ? 1 : 0);
}

int compare_scalars(const Scalar& left, const Scalar& right) {
  if (is_integral(left) && is_integral(right)) {
    return left.i < right.i ? -1 : (left.i > right.i ? 1 : 0);
  }
  if (is_integral(left)) return compare_integer_real(left.i, right.f);
  if (is_integral(right)) {
    const int order = compare_integer_real(right.i, left.f);
    return order == 2 ? 2 : -order;
  }
  return compare_reals(left.f, right.f);
}

// Whether two values are one value: one type and, for a float, one bit
// pattern, so that 0.0 and -0.0 are two values and a NaN is its own value.
bool same_reals(double left, double right) {
  return std::memcmp(&left, &right, sizeof left) == 0;
}

bool same_scalars(const Scalar& left, const Scalar& right) {
  if (left.tag != right.tag) return false;
  return left.tag == Tag::real ? same_reals(left.f, right.f)
                               : left.i == right.i;
}

bool same_objects(PyObject* left, PyObject* right) {
  if (Py_TYPE(left) != Py_TYPE(right)) return false;
  if (PyFloat_Check(left)) {
    return same_reals(PyFloat_AS_DOUBLE(left), PyFloat_AS_DOUBLE(right));
  }
  const int equal = PyObject_RichCompareBool(left, right, Py_EQ);
  if (equal < 0) throw py::error_already_set();
  return equal == 1;
}

bool comparison_holds(Op op, int order) {
  switch (op) {
    case Op::lt:
      return order == -1;
    case Op::le:
      return order == -1 || order == 0;
    case Op::gt:
      return order == 1;
    case Op::ge:
      return order == 1 || order == 0;
    case Op::eq:
      return order == 0;
    default:  // ne
      return order != 0;
  }
}

int64_t floor_divide_integers(int64_t left, int64_t right) {
  if (right == 0) raise_zero_division("integer division or modulo by zero");
  if (left == INT64_MIN && right == -1) raise_overflow();
  int64_t quotient = left / right;
  if ((left % right != 0) && ((left < 0) != (right < 0))) quotient -= 1;
  return quotient;
}

int64_t modulo_integers(int64_t left, int64_t right) {
  if (right == 0) raise_zero_division("integer modulo by zero");
  if (right == -1) return 0;
  int64_t remainder = left % right;
  if (remainder != 0 && ((remainder < 0) != (right < 0))) remainder += right;
  return remainder;
}

// CPython's float floor division and modulo.
double floor_divide_reals(double left, double right) {
  if (right == 0.0) raise_zero_division("float floor division by zero");
  double modulo = std::fmod(left, right);
  double quotient = (left - modulo) / right;
  if (modulo != 0.0) {
    if ((right < 0) != (modulo < 0)) quotient -= 1.0;
  }
  if (quotient != 0.0) {
    double floored = std::floor(quotient);
    if (quotient - floored > 0.5) floored += 1.0;
    return floored;
  }
  return std::copysign(0.0, left / right);
}

double modulo_reals(double left, double right) {
  if (right == 0.0) raise_zero_division("float modulo by zero");
  double modulo = std::fmod(left, right);
  if (modulo != 0.0) {
    if ((right < 0) != (modulo < 0)) modulo += right;
  } else {
    modulo = std::copysign(0.0, right);
  }
  return modulo;
}

int bit_length(uint64_t value) {
  return value == 0 ? 0 : 64 - __builtin_clzll(value);
}

// `left / right` of two ints, correctly rounded as Python's int true division
// is.
double divide_integers(int64_t left, int64_t right) {
  if (right == 0) raise_zero_division("division by zero");
  constexpr int64_t exact_bound = int64_t{1} << 53;
  if (left >= -exact_bound && left <= exact_bound && right >= -exact_bound &&
      right <= exact_bound) {
    return static_cast<double>(left) / static_cast<double>(right);
  }
  const bool negative = (left < 0) != (right < 0);
  if (left == 0) return negative ? -0.0 : 0.0;
  const uint64_t numerator = left < 0 ? 0 - static_cast<uint64_t>(left) : left;
  const uint64_t denominator =
      right < 0 ? 0 - static_cast<uint64_t>(right) : right;
  // a quotient of 55 to 57 bits, with the remainder as a sticky low bit, rounds
  // once to 53 bits
  const int shift = 56 - (bit_length(numerator) - bit_length(denominator));
  unsigned __int128 quotient;
  bool inexact;
  if (shift >= 0) {
    const unsigned __int128 scaled = static_cast<unsigned __int128>(numerator)
                                     << shift;
    quotient = scaled / denominator;
    inexact = scaled % denominator != 0;
  } else {
    const unsigned __int128 scaled = static_cast<unsigned __int128>(denominator)
                                     << -shift;
    quotient = numerator / scaled;
    inexact = numerator % scaled != 0;
  }
  const uint64_t bits = static_cast<uint64_t>(quotient) | (inexact ? 1 : 0);
  const double magnitude = std::ldexp(static_cast<double>(bits), -shift);
  return negative ? -magnitude : magnitude;
}

bool is_odd_integer(double value) {
  return std::fmod(std::fabs(value), 2.0) == 1.0;
}

// CPython's float power.
double power_reals(double base, double exponent) {
  if (exponent == 0.0) return 1.0;
  if (std::isnan(base)) return base;
  if (std::isnan(exponent)) return base == 1.0 ? 1.0 : exponent;
  if (std::isinf(exponent)) {
    const double magnitude = std::fabs(base);
    if (magnitude == 1.0) return 1.0;
    if ((exponent > 0.0) == (magnitude > 1.0)) return std::fabs(exponent);
    return 0.0;
  }
  if (std::isinf(base)) {
    const bool odd = is_odd_integer(exponent);
    if (exponent > 0.0) return odd ? base : std::fabs(base);
    return odd ? std::copysign(0.0, base) : 0.0;
  }
  if (base == 0.0) {
    const bool odd = is_odd_integer(exponent);
    if (exponent < 0.0) raise_zero_division("zero to a negative power");
    return odd ? base : 0.0;
  }
  bool negate = false;
  if (base < 0.0) {
    if (exponent != std::floor(exponent)) {
      throw PythonError(PyExc_ValueError,
                        "a negative number to a fractional power is complex");
    }
    base = -base;
    negate = is_odd_integer(exponent);
  }
  if (base == 1.0) return negate ? -1.0 : 1.0;
  double result = std::pow(base, exponent);
  if (std::isinf(result)) {
    throw PythonError(PyExc_OverflowError,
                      "(34, 'Numerical result out of range')");
  }
  return negate ? -result : result;
}

int64_t power_integers(int64_t base, int64_t exponent) {
  int64_t result = 1;
  while (exponent > 0) {
    if (exponent & 1) {
      if (__builtin_mul_overflow(result, base, &result)) raise_overflow();
    }
    exponent >>= 1;
    if (exponent > 0 && __builtin_mul_overflow(base, base, &base))
      raise_overflow();
  }
  return result;
}

int64_t integer_from_real(double value) {
  if (std::isnan(value))
    throw PythonError(PyExc_ValueError, "cannot convert float NaN to integer");
  if (std::isinf(value)) {
    throw PythonError(PyExc_OverflowError,
                      "cannot convert float infinity to integer");
  }
  if (value >= two_to_63 || value < -two_to_63) raise_overflow();
  return static_cast<int64_t>(value);
}

[[noreturn]] void raise_unsupported_bitwise(Op op) {
  throw PythonError(PyExc_TypeError,
                    std::string("unsupported operand type(s) for ") +
                        spelling_at(op).infix + ": 'float'");
}

// One operation on one row of scalars: the reference of every loop over domain
// values below.
Scalar apply_scalar(Op op, const Scalar* a) {
  switch (op) {
    case Op::symbol:
      break;
    case Op::add:
    case Op::sub:
    case Op::mul: {
      if (is_integral(a[0]) && is_integral(a[1])) {
        int64_t result;
        bool overflow =
            op == Op::add   ? __builtin_add_overflow(a[0].i, a[1].i, &result)
            : op == Op::sub ? __builtin_sub_overflow(a[0].i, a[1].i, &result)
                            : __builtin_mul_overflow(a[0].i, a[1].i, &result);
        if (overflow) raise_overflow();
        return integer_scalar(result);
      }
      const double left = as_real(a[0]), right = as_real(a[1]);
      return real_scalar(op == Op::add   ? left + right
                         : op == Op::sub ? left - right
                                         : left * right);
    }
    case Op::floordiv:
      if (is_integral(a[0]) && is_integral(a[1])) {
        return integer_scalar(floor_divide_integers(a[0].i, a[1].i));
      }
      return real_scalar(floor_divide_reals(as_real(a[0]), as_real(a[1])));
    case Op::mod:
      if (is_integral(a[0]) && is_integral(a[1])) {
        return integer_scalar(modulo_integers(a[0].i, a[1].i));
      }
      return real_scalar(modulo_reals(as_real(a[0]), as_real(a[1])));
    case Op::truediv:
      if (is_integral(a[0]) && is_integral(a[1])) {
        return real_scalar(divide_integers(a[0].i, a[1].i));
      }
      if (as_real(a[1]) == 0.0) raise_zero_division("float division by zero");
      return real_scalar(as_real(a[0]) / as_real(a[1]));
    case Op::neg:
      if (is_integral(a[0])) {
        if (a[0].i == INT64_MIN) raise_overflow();
        return integer_scalar(-a[0].i);
      }
      return real_scalar(-a[0].f);
    case Op::lt:
    case Op::le:
    case Op::gt:
    case Op::ge:
    case Op::eq:
    case Op::ne:
      return boolean_scalar(comparison_holds(op, compare_scalars(a[0], a[1])));
    case Op::pow:
      if (is_integral(a[0]) && is_integral(a[1]) && a[1].i >= 0) {
        return integer_scalar(power_integers(a[0].i, a[1].i));
      }
      return real_scalar(power_reals(as_real(a[0]), as_real(a[1])));
    case Op::bit_and:
    case Op::bit_or: {
      if (!is_integral(a[0]) || !is_integral(a[1]))
        raise_unsupported_bitwise(op);
      const int64_t result =
          op == Op::bit_and ? (a[0].i & a[1].i) : (a[0].i | a[1].i);
      if (a[0].tag == Tag::boolean && a[1].tag == Tag::boolean)
        return boolean_scalar(result != 0);
      return integer_scalar(result);
    }
    case Op::logical_not:
      return boolean_scalar(!truth(a[0]));
    case Op::absolute:
      if (is_integral(a[0])) {
        if (a[0].i == INT64_MIN) raise_overflow();
        return integer_scalar(a[0].i < 0 ? -a[0].i : a[0].i);
      }
      return real_scalar(std::fabs(a[0].f));
    case Op::to_float:
      return real_scalar(as_real(a[0]));
    case Op::floor:
    case Op::ceil:
    case Op::to_int:
      if (is_integral(a[0])) return integer_scalar(a[0].i);
      return integer_scalar(
          integer_from_real(op == Op::floor  ? std::floor(a[0].f)
                            : op == Op::ceil ? std::ceil(a[0].f)
                                             : std::trunc(a[0].f)));
    case Op::minimum:
      return compare_scalars(a[1], a[0]) == -1 ? a[1] : a[0];
    case Op::maximum:
      return compare_scalars(a[1], a[0]) == 1 ? a[1] : a[0];
    case Op::where:
      return truth(a[0]) ? a[1] : a[2];
  }
  throw std::logic_error("no operation");
}

// ---------------------------------------------------------------------------------------------
// Nodes and their interning.

struct Node;
using NodeHolder = std::shared_ptr<Node>;

struct Operand {
  NodeHolder node;  // empty for a constant
  Scalar constant;
  py::object big;  // an int constant outside int64, else empty
};

// The hash-cons key: the operation and, for each operand, its node's serial or
// its constant's kind (`Argument::kind`'s) and bits. A slot past the
// operation's arity stays zero.
struct Key {
  Op op;
  bool nodes[3];      // the operand is a node: `bits` holds its serial
  Kind kinds[3];      // a constant's kind; `Kind::object`: an int past int64
  uint64_t bits[3];   // a past-int64 int: its hash
  PyObject* bigs[3];  // a past-int64 int, held by its node or its caller
  bool operator==(const Key& other) const {
    if (op != other.op || std::memcmp(nodes, other.nodes, sizeof nodes) != 0 ||
        std::memcmp(kinds, other.kinds, sizeof kinds) != 0 ||
        std::memcmp(bits, other.bits, sizeof bits) != 0) {
      return false;
    }
    for (int index = 0; index < 3; ++index) {
      if (!nodes[index] && kinds[index] == Kind::object &&
          PyObject_RichCompareBool(bigs[index], other.bigs[index], Py_EQ) !=
              1) {
        return false;
      }
    }
    return true;
  }
};

struct KeyHash {
  size_t operator()(const Key& key) const {
    uint64_t hash = static_cast<uint64_t>(key.op) * 0x9E3779B97F4A7C15ull;
    for (int index = 0; index < 3; ++index) {
      hash ^= (key.bits[index] + static_cast<uint64_t>(key.kinds[index]) +
               key.nodes[index] + 0x9E3779B97F4A7C15ull + (hash << 6) +
               (hash >> 2));
    }
    return static_cast<size_t>(hash);
  }
};

uint64_t next_serial = 0;

// Leaked on purpose: nodes may die after static destruction began at
// interpreter exit.
std::unordered_map<Key, Node*, KeyHash>& intern_table() {
  static auto* table = new std::unordered_map<Key, Node*, KeyHash>();
  return *table;
}

std::vector<NodeHolder>& pending_release() {
  static auto* pending = new std::vector<NodeHolder>();
  return *pending;
}

struct Node : std::enable_shared_from_this<Node> {
  Op op;
  int arity;
  Operand operands[3];
  uint64_t serial;
  Key key;

  // Drops its operands one at a time, so that a deep chain dies without deep
  // recursion.
  ~Node() {
    static bool releasing = false;  // while one destructor drains `pending`
    auto& table = intern_table();
    auto found = table.find(key);
    if (found != table.end() && found->second == this) table.erase(found);
    auto& pending = pending_release();
    for (int index = 0; index < arity; ++index) {
      if (operands[index].node)
        pending.push_back(std::move(operands[index].node));
    }
    if (releasing) return;
    releasing = true;
    while (!pending.empty()) {
      NodeHolder last = std::move(pending.back());
      pending.pop_back();
      last.reset();
    }
    releasing = false;
  }
};

Key intern_key(Op op, const Operand* operands, int arity) {
  Key key{};
  key.op = op;
  for (int index = 0; index < arity; ++index) {
    const Operand& operand = operands[index];
    if (operand.node) {
      key.nodes[index] = true;
      key.bits[index] = operand.node->serial;
    } else if (operand.big) {
      key.kinds[index] = Kind::object;
      key.bits[index] = static_cast<uint64_t>(PyObject_Hash(operand.big.ptr()));
      key.bigs[index] = operand.big.ptr();
    } else {
      key.kinds[index] = kind_for_tag(operand.constant.tag);
      if (operand.constant.tag == Tag::real) {
        std::memcpy(&key.bits[index], &operand.constant.f, sizeof(double));
      } else {
        key.bits[index] = static_cast<uint64_t>(operand.constant.i);
      }
    }
  }
  return key;
}

NodeHolder interned_node(Op op, Operand* operands, int arity) {
  const Key key = intern_key(op, operands, arity);
  auto& table = intern_table();
  auto found = table.find(key);
  if (found != table.end()) return found->second->shared_from_this();
  auto node = std::make_shared<Node>();
  node->op = op;
  node->arity = arity;
  for (int index = 0; index < arity; ++index)
    node->operands[index] = std::move(operands[index]);
  node->serial = next_serial++;
  // the node's own key points at the node's own constants
  node->key = intern_key(op, node->operands, arity);
  table.emplace(node->key, node.get());
  return node;
}

NodeHolder& symbol_node() {
  static auto* symbol = new NodeHolder([] {
    Operand none[1];
    return interned_node(Op::symbol, none, 0);
  }());
  return *symbol;
}

// ---------------------------------------------------------------------------------------------
// Python operands.

py::object* constant_functions =
    nullptr;  // Python's own function an operation, for folding

std::string type_name(py::handle value) {
  return Py_TYPE(value.ptr())->tp_name;
}

PyTypeObject* node_type = nullptr;

bool is_node_handle(py::handle value) {
  return PyObject_TypeCheck(value.ptr(), node_type) != 0;
}

void check_number(py::handle value) {
  if (!(PyLong_Check(value.ptr()) || PyFloat_Check(value.ptr()))) {
    throw py::type_error(
        "a symbolic operand is a Node, an int or a float, not " +
        type_name(value));
  }
}

Operand operand_from_handle(py::handle value) {
  Operand operand;
  if (is_node_handle(value)) {
    operand.node = value.cast<NodeHolder>();
  } else if (PyBool_Check(value.ptr())) {
    operand.constant = boolean_scalar(value.ptr() == Py_True);
  } else if (PyLong_Check(value.ptr())) {
    int overflow = 0;
    const long long number =
        PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
    if (overflow != 0) {
      operand.big =
          py::reinterpret_steal<py::object>(PyNumber_Long(value.ptr()));
      if (!operand.big) throw py::error_already_set();
      return operand;
    }
    if (number == -1 && PyErr_Occurred()) throw py::error_already_set();
    operand.constant = integer_scalar(number);
  } else {
    operand.constant = real_scalar(PyFloat_AsDouble(value.ptr()));
  }
  return operand;
}

// The node for `op` on `operands`, or Python's own value when no operand is a
// node.
py::object make_operation(Op op, const py::handle* operands, int count) {
  const int arity = spelling_at(op).arity;
  if (count != arity) {
    throw py::type_error(std::string(spelling_at(op).name) + " takes " +
                         std::to_string(arity) + " operands, not " +
                         std::to_string(count));
  }
  bool any_node = false;
  for (int index = 0; index < count; ++index) {
    if (is_node_handle(operands[index])) {
      any_node = true;
    } else {
      check_number(operands[index]);
    }
  }
  if (!any_node) {
    py::tuple arguments(count);
    for (int index = 0; index < count; ++index) {
      arguments[index] = py::reinterpret_borrow<py::object>(operands[index]);
    }
    return constant_functions[static_cast<int>(op)](*arguments);
  }
  Operand built[3];
  for (int index = 0; index < count; ++index)
    built[index] = operand_from_handle(operands[index]);
  return py::cast(interned_node(op, built, arity));
}

py::object make_unary(Op op, py::handle value) {
  py::handle operands[1] = {value};
  return make_operation(op, operands, 1);
}

py::object make_binary(Op op, py::handle left, py::handle right) {
  py::handle operands[2] = {left, right};
  return make_operation(op, operands, 2);
}

const std::unordered_map<std::string_view, Op>& ops_by_name() {
  static auto* names = [] {
    auto* table = new std::unordered_map<std::string_view, Op>();
    for (int index = 1; index <= static_cast<int>(Op::where); ++index) {
      table->emplace(op_spellings[index].name, static_cast<Op>(index));
    }
    return table;
  }();
  return *names;
}

Op op_named(py::handle name) {
  Py_ssize_t length = 0;
  const char* text = PyUnicode_AsUTF8AndSize(name.ptr(), &length);
  if (text == nullptr) throw py::error_already_set();
  auto found =
      ops_by_name().find(std::string_view(text, static_cast<size_t>(length)));
  if (found == ops_by_name().end())
    throw py::key_error(std::string(text, length));
  return found->second;
}

py::object constant_object(const Scalar& value) { return scalar_object(value); }

py::object operand_object(const Operand& operand) {
  if (operand.node) return py::cast(operand.node);
  if (operand.big) return operand.big;
  return constant_object(operand.constant);
}

void spell(const Node& node, std::string& out) {
  if (node.op == Op::symbol) {
    out += "T";
    return;
  }
  auto spell_operand = [&out](const Operand& operand) {
    if (operand.node) {
      spell(*operand.node, out);
    } else {
      out += py::repr(operand_object(operand)).cast<std::string>();
    }
  };
  const OpSpelling& spelling = spelling_at(node.op);
  if (node.op == Op::neg) {
    out += "(-";
    spell_operand(node.operands[0]);
    out += ")";
  } else if (spelling.infix != nullptr) {
    out += "(";
    spell_operand(node.operands[0]);
    out += " ";
    out += spelling.infix;
    out += " ";
    spell_operand(node.operands[1]);
    out += ")";
  } else {
    out += spelling.name;
    out += "(";
    for (int index = 0; index < node.arity; ++index) {
      if (index) out += ", ";
      spell_operand(node.operands[index]);
    }
    out += ")";
  }
}

std::string spelled(const Node& node) {
  std::string out;
  spell(node, out);
  return out;
}

py::tuple node_key(const Node& node) {
  py::tuple key(node.arity + 1);
  key[0] = py::str(spelling_at(node.op).name);
  for (int index = 0; index < node.arity; ++index) {
    const Operand& operand = node.operands[index];
    if (operand.node) {
      key[index + 1] = py::make_tuple("node", operand.node->serial);
    } else {
      const char* name = operand.constant.tag == Tag::real      ? "float"
                         : operand.constant.tag == Tag::boolean ? "bool"
                                                                : "int";
      key[index + 1] = py::make_tuple(name, operand_object(operand));
    }
  }
  return key;
}

// ---------------------------------------------------------------------------------------------
// Domain values.

struct DomainValues {
  Kind kind = Kind::integer;
  std::vector<int64_t>
      integers;               // integer; mixed: its integer and boolean values
  std::vector<double> reals;  // real; mixed: its real values
  std::vector<uint8_t> truths;      // boolean
  std::vector<Tag> tags;            // mixed
  std::vector<py::object> objects;  // object: Python's own values

  size_t bytes_held() const {
    return integers.capacity() * sizeof(int64_t) +
           reals.capacity() * sizeof(double) + truths.capacity() +
           tags.capacity() * sizeof(Tag) +
           objects.capacity() * sizeof(py::object);
  }

  // The value at `index` as Python's object.
  py::object object_at(size_t index) const;

  Scalar at(size_t index) const {
    switch (kind) {
      case Kind::integer:
        return integer_scalar(integers[index]);
      case Kind::boolean:
        return boolean_scalar(truths[index] != 0);
      case Kind::real:
        return real_scalar(reals[index]);
      case Kind::mixed:
        break;
    }
    return tags[index] == Tag::real ? real_scalar(reals[index])
                                    : Scalar{tags[index], integers[index], 0.0};
  }
};

// A node's operand while its node's domain values are computed: its own domain
// values, or a constant.
struct Argument {
  const DomainValues* values = nullptr;
  Scalar constant;
  PyObject* big = nullptr;  // an int constant outside int64

  Kind kind() const {
    if (big != nullptr) return Kind::object;
    return values ? values->kind : kind_for_tag(constant.tag);
  }
  py::object object_at(size_t index) const {
    if (big != nullptr) return py::reinterpret_borrow<py::object>(big);
    return values ? values->object_at(index) : scalar_object(constant);
  }
  bool integral() const {
    return kind() == Kind::integer || kind() == Kind::boolean;
  }
  Scalar at(size_t index) const {
    return values ? values->at(index) : constant;
  }
};

// Typed views of an argument, with a scratch buffer when the argument is not
// stored that way.
const int64_t* integers_view(const Argument& argument, size_t size,
                             std::vector<int64_t>& scratch) {
  if (argument.values && argument.values->kind == Kind::integer) {
    return argument.values->integers.data();
  }
  scratch.resize(size);
  if (argument.values) {
    const uint8_t* truths = argument.values->truths.data();
    for (size_t index = 0; index < size; ++index)
      scratch[index] = truths[index];
  } else {
    for (size_t index = 0; index < size; ++index)
      scratch[index] = argument.constant.i;
  }
  return scratch.data();
}

const double* reals_view(const Argument& argument, size_t size,
                         std::vector<double>& scratch) {
  if (argument.values && argument.values->kind == Kind::real)
    return argument.values->reals.data();
  scratch.resize(size);
  if (!argument.values) {
    const double value = as_real(argument.constant);
    for (size_t index = 0; index < size; ++index) scratch[index] = value;
  } else if (argument.values->kind == Kind::integer) {
    const int64_t* integers = argument.values->integers.data();
    for (size_t index = 0; index < size; ++index)
      scratch[index] = static_cast<double>(integers[index]);
  } else {
    const uint8_t* truths = argument.values->truths.data();
    for (size_t index = 0; index < size; ++index)
      scratch[index] = truths[index];
  }
  return scratch.data();
}

const uint8_t* truths_view(const Argument& argument, size_t size,
                           std::vector<uint8_t>& scratch) {
  if (argument.values && argument.values->kind == Kind::boolean) {
    return argument.values->truths.data();
  }
  scratch.resize(size);
  if (!argument.values) {
    const uint8_t value = truth(argument.constant);
    for (size_t index = 0; index < size; ++index) scratch[index] = value;
  } else if (argument.values->kind == Kind::integer) {
    const int64_t* integers = argument.values->integers.data();
    for (size_t index = 0; index < size; ++index)
      scratch[index] = integers[index] != 0;
  } else {
    const double* reals = argument.values->reals.data();
    for (size_t index = 0; index < size; ++index)
      scratch[index] = reals[index] != 0.0;
  }
  return scratch.data();
}

DomainValues integer_values(size_t size) {
  DomainValues values;
  values.kind = Kind::integer;
  values.integers.resize(size);
  return values;
}

DomainValues real_values(size_t size) {
  DomainValues values;
  values.kind = Kind::real;
  values.reals.resize(size);
  return values;
}

DomainValues boolean_values(size_t size) {
  DomainValues values;
  values.kind = Kind::boolean;
  values.truths.resize(size);
  return values;
}

// Mixed domain values that all have one type, stored as that type's.
DomainValues uniform_when_possible(DomainValues values) {
  if (values.kind != Kind::mixed || values.tags.empty()) return values;
  const Tag first = values.tags[0];
  for (Tag tag : values.tags) {
    if (tag != first) return values;
  }
  DomainValues uniform;
  uniform.kind = kind_for_tag(first);
  if (first == Tag::integer) {
    uniform.integers = std::move(values.integers);
  } else if (first == Tag::real) {
    uniform.reals = std::move(values.reals);
  } else {
    uniform.truths.resize(values.integers.size());
    for (size_t index = 0; index < values.integers.size(); ++index) {
      uniform.truths[index] = values.integers[index] != 0;
    }
  }
  return uniform;
}

py::object DomainValues::object_at(size_t index) const {
  return kind == Kind::object ? objects[index] : scalar_object(at(index));
}

// Object domain values stored as native ones when every value fits one.
DomainValues native_when_possible(DomainValues values) {
  const size_t size = values.objects.size();
  DomainValues native;
  native.kind = Kind::mixed;
  native.integers.resize(size);
  native.reals.resize(size);
  native.tags.resize(size);
  for (size_t index = 0; index < size; ++index) {
    PyObject* value = values.objects[index].ptr();
    if (PyBool_Check(value)) {
      native.tags[index] = Tag::boolean;
      native.integers[index] = value == Py_True;
    } else if (PyFloat_Check(value)) {
      native.tags[index] = Tag::real;
      native.reals[index] = PyFloat_AS_DOUBLE(value);
    } else {
      int overflow = 0;
      const long long number = PyLong_AsLongLongAndOverflow(value, &overflow);
      if (overflow != 0) return values;
      native.tags[index] = Tag::integer;
      native.integers[index] = number;
    }
  }
  return uniform_when_possible(std::move(native));
}

// The domain values of `op` on `arguments` computed by Python's own function
// at every T, in domain order: exact past int64. A complex value refuses as the
// native domain values do.
DomainValues values_by_objects(Op op, const Argument* arguments, int arity,
                               size_t size) {
  const py::object& function = constant_functions[static_cast<int>(op)];
  DomainValues values;
  values.kind = Kind::object;
  values.objects.reserve(size);
  for (size_t index = 0; index < size; ++index) {
    py::tuple row(arity);
    for (int k = 0; k < arity; ++k) row[k] = arguments[k].object_at(index);
    py::object value = function(*row);
    if (PyComplex_Check(value.ptr())) {
      throw PythonError(PyExc_ValueError,
                        "a negative number to a fractional power is complex");
    }
    values.objects.push_back(std::move(value));
  }
  return native_when_possible(std::move(values));
}

// The domain values of `op` on `arguments`, one row at a time through
// `apply_scalar`; raises at the first `T` whose row raises.
DomainValues values_by_rows(Op op, const Argument* arguments, int arity,
                            size_t size) {
  DomainValues values;
  values.kind = Kind::mixed;
  values.integers.resize(size);
  values.reals.resize(size);
  values.tags.resize(size);
  Scalar row[3];
  try {
    for (size_t index = 0; index < size; ++index) {
      for (int k = 0; k < arity; ++k) row[k] = arguments[k].at(index);
      const Scalar value = apply_scalar(op, row);
      values.tags[index] = value.tag;
      if (value.tag == Tag::real) {
        values.reals[index] = value.f;
      } else {
        values.integers[index] = value.i;
      }
    }
  } catch (const Int64Overflow&) {
    return values_by_objects(op, arguments, arity, size);
  }
  return uniform_when_possible(std::move(values));
}

struct Scratch {
  std::vector<int64_t> integers[3];
  std::vector<double> reals[3];
  std::vector<uint8_t> truths[3];
};

template <typename Function>
DomainValues integer_loop(const int64_t* left, const int64_t* right,
                          size_t size, Function function, bool& failed) {
  DomainValues values = integer_values(size);
  int64_t* out = values.integers.data();
  bool any_failed = false;
  for (size_t index = 0; index < size; ++index)
    any_failed |= function(left[index], right[index], out[index]);
  failed = any_failed;
  return values;
}

template <typename Function>
DomainValues real_loop(const double* left, const double* right, size_t size,
                       Function function) {
  DomainValues values = real_values(size);
  double* out = values.reals.data();
  for (size_t index = 0; index < size; ++index)
    out[index] = function(left[index], right[index]);
  return values;
}

template <typename Function>
DomainValues boolean_loop_integers(const int64_t* left, const int64_t* right,
                                   size_t size, Function function) {
  DomainValues values = boolean_values(size);
  uint8_t* out = values.truths.data();
  for (size_t index = 0; index < size; ++index)
    out[index] = function(left[index], right[index]);
  return values;
}

template <typename Function>
DomainValues boolean_loop_reals(const double* left, const double* right,
                                size_t size, Function function) {
  DomainValues values = boolean_values(size);
  uint8_t* out = values.truths.data();
  for (size_t index = 0; index < size; ++index)
    out[index] = function(left[index], right[index]);
  return values;
}

// The domain values of `op` on `arguments`: a tight loop over typed arrays
// where the operand types are uniform, else row by row. A loop that meets a row
// Python would raise at is computed again row by row, which raises at that row.
DomainValues apply_values(Op op, const Argument* arguments, int arity,
                          size_t size, Scratch& scratch) {
  for (int k = 0; k < arity; ++k) {
    if (arguments[k].kind() == Kind::object)
      return values_by_objects(op, arguments, arity, size);
  }
  for (int k = 0; k < arity; ++k) {
    if (arguments[k].kind() == Kind::mixed)
      return values_by_rows(op, arguments, arity, size);
  }
  const Argument& left = arguments[0];
  const Argument& right = arguments[arity > 1 ? 1 : 0];
  const bool both_integral = arity >= 2 && left.integral() && right.integral();
  bool failed = false;
  switch (op) {
    case Op::add:
    case Op::sub:
    case Op::mul: {
      if (both_integral) {
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        const int64_t* b = integers_view(right, size, scratch.integers[1]);
        DomainValues values =
            op == Op::add ? integer_loop(
                                a, b, size,
                                [](int64_t x, int64_t y, int64_t& r) {
                                  return __builtin_add_overflow(x, y, &r);
                                },
                                failed)
            : op == Op::sub ? integer_loop(
                                  a, b, size,
                                  [](int64_t x, int64_t y, int64_t& r) {
                                    return __builtin_sub_overflow(x, y, &r);
                                  },
                                  failed)
                            : integer_loop(
                                  a, b, size,
                                  [](int64_t x, int64_t y, int64_t& r) {
                                    return __builtin_mul_overflow(x, y, &r);
                                  },
                                  failed);
        if (failed) break;
        return values;
      }
      const double* a = reals_view(left, size, scratch.reals[0]);
      const double* b = reals_view(right, size, scratch.reals[1]);
      if (op == Op::add)
        return real_loop(a, b, size, [](double x, double y) { return x + y; });
      if (op == Op::sub)
        return real_loop(a, b, size, [](double x, double y) { return x - y; });
      return real_loop(a, b, size, [](double x, double y) { return x * y; });
    }
    case Op::floordiv:
    case Op::mod: {
      if (!both_integral) break;
      const int64_t* a = integers_view(left, size, scratch.integers[0]);
      const int64_t* b = integers_view(right, size, scratch.integers[1]);
      DomainValues values = integer_values(size);
      int64_t* out = values.integers.data();
      for (size_t index = 0; index < size; ++index) {
        const int64_t x = a[index], y = b[index];
        if (y == 0 || (y == -1 && x == INT64_MIN)) {
          failed = op == Op::floordiv || y == 0;
          if (failed) break;
          out[index] = 0;
          continue;
        }
        const int64_t quotient = x / y, remainder = x % y;
        const bool adjust = remainder != 0 && ((remainder < 0) != (y < 0));
        out[index] = op == Op::floordiv ? quotient - adjust
                                        : remainder + (adjust ? y : 0);
      }
      if (failed) break;
      return values;
    }
    case Op::truediv: {
      DomainValues values = real_values(size);
      double* out = values.reals.data();
      if (both_integral) {
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        const int64_t* b = integers_view(right, size, scratch.integers[1]);
        for (size_t index = 0; index < size; ++index) {
          if (b[index] == 0) {
            failed = true;
            break;
          }
          out[index] = divide_integers(a[index], b[index]);
        }
      } else {
        const double* a = reals_view(left, size, scratch.reals[0]);
        const double* b = reals_view(right, size, scratch.reals[1]);
        for (size_t index = 0; index < size; ++index) {
          failed |= b[index] == 0.0;
          out[index] = a[index] / b[index];
        }
      }
      if (failed) break;
      return values;
    }
    case Op::lt:
    case Op::le:
    case Op::gt:
    case Op::ge:
    case Op::eq:
    case Op::ne: {
      if (both_integral) {
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        const int64_t* b = integers_view(right, size, scratch.integers[1]);
        switch (op) {
          case Op::lt:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x < y; });
          case Op::le:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x <= y; });
          case Op::gt:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x > y; });
          case Op::ge:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x >= y; });
          case Op::eq:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x == y; });
          default:
            return boolean_loop_integers(
                a, b, size, [](int64_t x, int64_t y) { return x != y; });
        }
      }
      if (left.kind() == Kind::real && right.kind() == Kind::real) {
        const double* a = reals_view(left, size, scratch.reals[0]);
        const double* b = reals_view(right, size, scratch.reals[1]);
        switch (op) {
          case Op::lt:
            return boolean_loop_reals(a, b, size,
                                      [](double x, double y) { return x < y; });
          case Op::le:
            return boolean_loop_reals(
                a, b, size, [](double x, double y) { return x <= y; });
          case Op::gt:
            return boolean_loop_reals(a, b, size,
                                      [](double x, double y) { return x > y; });
          case Op::ge:
            return boolean_loop_reals(
                a, b, size, [](double x, double y) { return x >= y; });
          case Op::eq:
            return boolean_loop_reals(
                a, b, size, [](double x, double y) { return x == y; });
          default:
            return boolean_loop_reals(
                a, b, size, [](double x, double y) { return x != y; });
        }
      }
      break;  // an int against a float: compared exactly, row by row
    }
    case Op::minimum:
    case Op::maximum:
    case Op::where: {
      // the operand taken keeps its type, so the loop needs the two candidates
      // of one kind
      const Argument& then = op == Op::where ? arguments[1] : left;
      const Argument& otherwise = op == Op::where ? arguments[2] : right;
      if (then.kind() != otherwise.kind()) break;
      std::vector<uint8_t> take_then(size);
      if (op == Op::where) {
        const uint8_t* condition =
            truths_view(arguments[0], size, scratch.truths[0]);
        for (size_t index = 0; index < size; ++index)
          take_then[index] = condition[index];
      } else if (then.kind() == Kind::real) {
        const double* a = reals_view(left, size, scratch.reals[0]);
        const double* b = reals_view(right, size, scratch.reals[1]);
        // Python's min takes its second operand only when it is smaller, max
        // only when larger
        for (size_t index = 0; index < size; ++index) {
          take_then[index] = op == Op::minimum ? !(b[index] < a[index])
                                               : !(b[index] > a[index]);
        }
      } else {
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        const int64_t* b = integers_view(right, size, scratch.integers[1]);
        for (size_t index = 0; index < size; ++index) {
          take_then[index] = op == Op::minimum ? !(b[index] < a[index])
                                               : !(b[index] > a[index]);
        }
      }
      if (then.kind() == Kind::real) {
        const double* a = reals_view(then, size, scratch.reals[1]);
        const double* b = reals_view(otherwise, size, scratch.reals[2]);
        DomainValues values = real_values(size);
        for (size_t index = 0; index < size; ++index)
          values.reals[index] = take_then[index] ? a[index] : b[index];
        return values;
      }
      if (then.kind() == Kind::boolean) {
        const uint8_t* a = truths_view(then, size, scratch.truths[1]);
        const uint8_t* b = truths_view(otherwise, size, scratch.truths[2]);
        DomainValues values = boolean_values(size);
        for (size_t index = 0; index < size; ++index)
          values.truths[index] = take_then[index] ? a[index] : b[index];
        return values;
      }
      const int64_t* a = integers_view(then, size, scratch.integers[1]);
      const int64_t* b = integers_view(otherwise, size, scratch.integers[2]);
      DomainValues values = integer_values(size);
      for (size_t index = 0; index < size; ++index)
        values.integers[index] = take_then[index] ? a[index] : b[index];
      return values;
    }
    case Op::logical_not: {
      const uint8_t* a = truths_view(left, size, scratch.truths[0]);
      DomainValues values = boolean_values(size);
      for (size_t index = 0; index < size; ++index)
        values.truths[index] = !a[index];
      return values;
    }
    case Op::bit_and:
    case Op::bit_or: {
      if (left.kind() == Kind::boolean && right.kind() == Kind::boolean) {
        const uint8_t* a = truths_view(left, size, scratch.truths[0]);
        const uint8_t* b = truths_view(right, size, scratch.truths[1]);
        DomainValues values = boolean_values(size);
        for (size_t index = 0; index < size; ++index) {
          values.truths[index] =
              op == Op::bit_and ? (a[index] & b[index]) : (a[index] | b[index]);
        }
        return values;
      }
      if (!both_integral) break;  // a float raises TypeError, row by row
      const int64_t* a = integers_view(left, size, scratch.integers[0]);
      const int64_t* b = integers_view(right, size, scratch.integers[1]);
      DomainValues values = integer_values(size);
      for (size_t index = 0; index < size; ++index) {
        values.integers[index] =
            op == Op::bit_and ? (a[index] & b[index]) : (a[index] | b[index]);
      }
      return values;
    }
    case Op::neg:
    case Op::absolute: {
      if (left.integral()) {
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        DomainValues values = integer_values(size);
        bool any_minimum = false;
        for (size_t index = 0; index < size; ++index) {
          const int64_t x = a[index];
          any_minimum |= x == INT64_MIN;
          values.integers[index] =
              op == Op::neg ? 0 - static_cast<uint64_t>(x)
                            : (x < 0 ? 0 - static_cast<uint64_t>(x) : x);
        }
        if (any_minimum) break;
        return values;
      }
      const double* a = reals_view(left, size, scratch.reals[0]);
      DomainValues values = real_values(size);
      for (size_t index = 0; index < size; ++index) {
        values.reals[index] = op == Op::neg ? -a[index] : std::fabs(a[index]);
      }
      return values;
    }
    case Op::to_float: {
      DomainValues values = real_values(size);
      const double* a = reals_view(left, size, scratch.reals[0]);
      std::memcpy(values.reals.data(), a, size * sizeof(double));
      return values;
    }
    case Op::floor:
    case Op::ceil:
    case Op::to_int: {
      if (left.integral()) {
        DomainValues values = integer_values(size);
        const int64_t* a = integers_view(left, size, scratch.integers[0]);
        std::memcpy(values.integers.data(), a, size * sizeof(int64_t));
        return values;
      }
      const double* a = reals_view(left, size, scratch.reals[0]);
      DomainValues values = integer_values(size);
      bool outside = false;
      for (size_t index = 0; index < size; ++index) {
        const double value = op == Op::floor  ? std::floor(a[index])
                             : op == Op::ceil ? std::ceil(a[index])
                                              : std::trunc(a[index]);
        const bool inside =
            value >= -two_to_63 && value < two_to_63;  // false for NaN
        outside |= !inside;
        values.integers[index] = inside ? static_cast<int64_t>(value) : 0;
      }
      if (outside) break;
      return values;
    }
    default:
      break;
  }
  return values_by_rows(op, arguments, arity, size);
}

// ---------------------------------------------------------------------------------------------
// The memo of one symbol domain.

struct Decision {
  bool mixed = false;
  bool holds = false;    // all or none, when not mixed
  int64_t holds_at = 0;  // mixed: the first T where it holds
  int64_t fails_at = 0;  // mixed: the first T where it does not
};

struct MemoEntry {
  NodeHolder node;  // the memo holds each node it evaluated for its own life
  DomainValues values;
  py::object listed;  // `values`'s list, built at its first ask
};

class DomainMemo {
 public:
  explicit DomainMemo(std::vector<int64_t> token_counts)
      : token_counts_(std::move(token_counts)) {}

  size_t size() const { return token_counts_.size(); }

  const DomainValues& evaluate(Node& root) {
    auto found = memo_.find(&root);
    if (found != memo_.end()) return found->second.values;
    std::vector<Node*> stack{&root};
    while (!stack.empty()) {
      Node* node = stack.back();
      if (memo_.count(node)) {
        stack.pop_back();
        continue;
      }
      bool pending = false;
      for (int index = 0; index < node->arity; ++index) {
        Node* child = node->operands[index].node.get();
        if (child != nullptr && !memo_.count(child)) {
          stack.push_back(child);
          pending = true;
        }
      }
      if (pending) continue;
      stack.pop_back();
      DomainValues values = apply(*node);
      element_evaluations_ += size();
      domain_values_bytes_ += values.bytes_held();
      memo_.emplace(node,
                    MemoEntry{node->shared_from_this(), std::move(values)});
    }
    return memo_.at(&root).values;
  }

  // True or False when `condition` holds at every T or at none; else the
  // first T where it holds and the first where it does not. A node's answer
  // is memoized: asked again, it is read, never computed again. A plain
  // number is its own truth.
  py::object decide(py::handle condition) {
    ++decide_calls_;
    if (!is_node_handle(condition)) {
      check_number(condition);
      return py::bool_(PyObject_IsTrue(condition.ptr()) == 1);
    }
    Node& node = condition.cast<Node&>();
    auto found = decisions_.find(&node);
    if (found == decisions_.end()) {
      found = decisions_.emplace(&node, decision_over_domain(node)).first;
    } else {
      ++decide_memo_hits_;
    }
    const Decision& decision = found->second;
    if (decision.mixed) {
      return py::make_tuple(decision.holds_at, decision.fails_at);
    }
    return py::bool_(decision.holds);
  }

  // The index of the first value that is not the first one (one type and, for
  // a float, one bit pattern); the domain's size when there is none.
  size_t first_change(Node& node) {
    const DomainValues& values = evaluate(node);
    const size_t count = size();
    size_t index = 0;
    switch (values.kind) {
      case Kind::integer:
        while (index < count && values.integers[index] == values.integers[0])
          ++index;
        break;
      case Kind::boolean:
        while (index < count && values.truths[index] == values.truths[0])
          ++index;
        break;
      case Kind::real:
        while (index < count &&
               same_reals(values.reals[index], values.reals[0]))
          ++index;
        break;
      case Kind::mixed: {
        const Scalar first = values.at(0);
        while (index < count && same_scalars(values.at(index), first)) ++index;
        break;
      }
      case Kind::object: {
        PyObject* first = values.objects[0].ptr();
        while (index < count &&
               same_objects(values.objects[index].ptr(), first))
          ++index;
        break;
      }
    }
    return index;
  }

  // None when the node is one value at every T (`first_change`); else the
  // first T and the first T where the value is not the first one.
  py::object change_witnesses(Node& node) {
    const size_t index = first_change(node);
    if (index == size()) return py::none();
    return py::make_tuple(token_counts_[0], token_counts_[index]);
  }

  // The one value the node takes at every T (`first_change`), else None.
  py::object constant(Node& node) {
    if (first_change(node) != size()) return py::none();
    return evaluate(node).object_at(0);
  }

  py::object value_at_index(Node& node, size_t index) {
    return evaluate(node).object_at(index);
  }

  // The node's values as one Python list, built once: every ask returns that
  // list.
  py::object values(Node& node) {
    evaluate(node);
    MemoEntry& entry = memo_.at(&node);
    if (!entry.listed) entry.listed = listed(entry.values);
    return entry.listed;
  }

  bool holds(const Node& node) const { return memo_.count(&node) != 0; }
  uint64_t decide_calls() const { return decide_calls_; }
  uint64_t decide_memo_hits() const { return decide_memo_hits_; }
  size_t decided_conditions() const { return decisions_.size(); }
  size_t evaluated_nodes() const { return memo_.size(); }
  uint64_t element_evaluations() const { return element_evaluations_; }
  size_t domain_values_bytes() const { return domain_values_bytes_; }

 private:
  py::object listed(const DomainValues& values) const {
    const size_t count = size();
    py::list listed_values(count);
    for (size_t index = 0; index < count; ++index) {
      PyObject* value;
      switch (values.kind) {
        case Kind::integer:
          value = PyLong_FromLongLong(values.integers[index]);
          break;
        case Kind::boolean:
          value = values.truths[index] ? Py_True : Py_False;
          Py_INCREF(value);
          break;
        case Kind::real:
          value = PyFloat_FromDouble(values.reals[index]);
          break;
        default:  // mixed, object
          value = values.object_at(index).release().ptr();
          break;
      }
      if (value == nullptr) throw py::error_already_set();
      PyList_SET_ITEM(listed_values.ptr(), static_cast<Py_ssize_t>(index),
                      value);
    }
    return listed_values;
  }

  Decision decision_over_domain(Node& condition) {
    const DomainValues& values = evaluate(condition);
    const size_t count = size();
    std::vector<uint8_t> scratch;
    const uint8_t* truths;
    if (values.kind == Kind::object) {
      scratch.resize(count);
      for (size_t index = 0; index < count; ++index) {
        const int holds = PyObject_IsTrue(values.objects[index].ptr());
        if (holds < 0) throw py::error_already_set();
        scratch[index] = holds;
      }
      truths = scratch.data();
    } else if (values.kind == Kind::mixed) {
      scratch.resize(count);
      for (size_t index = 0; index < count; ++index) {
        scratch[index] = truth(values.at(index));
      }
      truths = scratch.data();
    } else {
      Argument argument;
      argument.values = &values;
      truths = truths_view(argument, count, scratch);
    }
    const void* first_false = std::memchr(truths, 0, count);
    size_t first_true = 0;
    while (first_true < count && truths[first_true] == 0) ++first_true;
    Decision decision;
    if (first_false == nullptr) {
      decision.holds = true;
    } else if (first_true < count) {
      decision.mixed = true;
      decision.holds_at = token_counts_[first_true];
      decision.fails_at =
          token_counts_[static_cast<const uint8_t*>(first_false) - truths];
    }
    return decision;
  }

  DomainValues apply(const Node& node) {
    const size_t count = size();
    if (node.op == Op::symbol) {
      DomainValues values = integer_values(count);
      std::memcpy(values.integers.data(), token_counts_.data(),
                  count * sizeof(int64_t));
      return values;
    }
    Argument arguments[3];
    for (int index = 0; index < node.arity; ++index) {
      const Operand& operand = node.operands[index];
      if (operand.node) {
        arguments[index].values = &memo_.at(operand.node.get()).values;
      } else {
        arguments[index].constant = operand.constant;
        arguments[index].big = operand.big.ptr();
      }
    }
    return apply_values(node.op, arguments, node.arity, count, scratch_);
  }

  std::vector<int64_t> token_counts_;
  std::unordered_map<const Node*, MemoEntry> memo_;
  Scratch scratch_;
  // a decision is held while its node is: the memo above holds every node it
  // decided, since deciding evaluates the node first
  std::unordered_map<const Node*, Decision> decisions_;
  uint64_t element_evaluations_ = 0;
  size_t domain_values_bytes_ = 0;
  uint64_t decide_calls_ = 0;
  uint64_t decide_memo_hits_ = 0;
};

}  // namespace

void bind_symbolic_dag(py::module_& module) {
  module.doc() =
      "The size DAG of ultrasim.frontend.symbolic and its evaluation over a "
      "symbol domain.";

  py::register_exception_translator([](std::exception_ptr pointer) {
    try {
      if (pointer) std::rethrow_exception(pointer);
    } catch (const PythonError& error) {
      PyErr_SetString(error.type, error.what());
    }
  });

  py::module_ operator_module = py::module_::import("operator");
  py::module_ math_module = py::module_::import("math");
  py::module_ builtins = py::module_::import("builtins");
  // leaked: Python's own functions outlive every node, and no destructor runs
  // after finalization
  auto* functions = new py::object[static_cast<int>(Op::where) + 1];
  const char* operator_names[] = {nullptr, "add",     "sub", "mul", "floordiv",
                                  "mod",   "truediv", "neg", "lt",  "le",
                                  "gt",    "ge",      "eq",  "ne",  "pow",
                                  "and_",  "or_",     "not_"};
  for (int index = 1; index <= static_cast<int>(Op::logical_not); ++index) {
    functions[index] = operator_module.attr(operator_names[index]);
  }
  functions[static_cast<int>(Op::absolute)] = builtins.attr("abs");
  functions[static_cast<int>(Op::to_float)] = builtins.attr("float");
  functions[static_cast<int>(Op::floor)] = math_module.attr("floor");
  functions[static_cast<int>(Op::ceil)] = math_module.attr("ceil");
  functions[static_cast<int>(Op::to_int)] = builtins.attr("int");
  functions[static_cast<int>(Op::minimum)] = builtins.attr("min");
  functions[static_cast<int>(Op::maximum)] = builtins.attr("max");
  functions[static_cast<int>(Op::where)] = py::cpp_function(
      [](py::object condition, py::object then, py::object otherwise) {
        const int holds = PyObject_IsTrue(condition.ptr());
        if (holds < 0) throw py::error_already_set();
        return holds ? then : otherwise;
      });
  constant_functions = functions;

  auto node_class = py::class_<Node, NodeHolder>(
      module, "Node",
      "One operation of the DAG over `T`, or `T` itself. Build it with the "
      "operators and the "
      "functions of `symbolic`, never with a constructor, so that equal nodes "
      "are one node.");
  node_type = reinterpret_cast<PyTypeObject*>(node_class.ptr());
  node_class
      .def_property_readonly(
          "op", [](const Node& node) { return spelling_at(node.op).name; })
      .def_property_readonly(
          "operands",
          [](const Node& node) {
            py::tuple operands(node.arity);
            for (int index = 0; index < node.arity; ++index) {
              operands[index] = operand_object(node.operands[index]);
            }
            return operands;
          })
      .def_property_readonly(
          "key", &node_key,
          "The hash-cons key: the operation and its operands' keys, shared by "
          "two nodes exactly when they are one node.")
      .def_property_readonly("serial",
                             [](const Node& node) { return node.serial; })
      .def("__repr__", [](const Node& node) { return spelled(node); })
      .def("__bool__",
           [](const Node& node) -> bool {
             throw py::type_error("a symbolic expression has no truth value: " +
                                  spelled(node));
           })
      .def("__add__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::add, self, other);
           })
      .def("__radd__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::add, other, self);
           })
      .def("__sub__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::sub, self, other);
           })
      .def("__rsub__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::sub, other, self);
           })
      .def("__mul__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::mul, self, other);
           })
      .def("__rmul__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::mul, other, self);
           })
      .def("__floordiv__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::floordiv, self, other);
           })
      .def("__rfloordiv__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::floordiv, other, self);
           })
      .def("__mod__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::mod, self, other);
           })
      .def("__rmod__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::mod, other, self);
           })
      .def("__truediv__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::truediv, self, other);
           })
      .def("__rtruediv__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::truediv, other, self);
           })
      .def("__pow__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::pow, self, other);
           })
      .def("__rpow__",
           [](py::handle self, py::handle other) {
             return make_binary(Op::pow, other, self);
           })
      .def("__neg__",
           [](py::handle self) { return make_unary(Op::neg, self); });

  module.attr("T") = py::cast(symbol_node());

  module.def(
      "make",
      [](py::handle op, py::args operands) {
        std::vector<py::handle> handles(operands.begin(), operands.end());
        return make_operation(op_named(op), handles.data(),
                              static_cast<int>(handles.size()));
      },
      "The node for the operation named `op` on `operands`; the plain number "
      "Python gives when no "
      "operand is a node; the existing node when it was built before.");

  struct Unary {
    const char* name;
    Op op;
    const char* doc;
  };
  for (const Unary& unary :
       {Unary{"ceil", Op::ceil, "`math.ceil`."},
        Unary{"floor", Op::floor, "`math.floor`."},
        Unary{"float_", Op::to_float, "Python's `float()`."},
        Unary{"abs_", Op::absolute, "Python's `abs()`."},
        Unary{"not_", Op::logical_not, "`not value`, a bool."},
        Unary{"int_", Op::to_int,
              "Python's `int()`: truncation toward zero."}}) {
    const Op op = unary.op;
    module.def(
        unary.name, [op](py::handle value) { return make_unary(op, value); },
        py::arg("value"), unary.doc);
  }
  struct Binary {
    const char* name;
    Op op;
    const char* doc;
  };
  for (const Binary& binary :
       {Binary{"and_", Op::bit_and,
               "`left & right`: on two booleans their conjunction, both "
               "evaluated."},
        Binary{"or_", Op::bit_or,
               "`left | right`: on two booleans their disjunction, both "
               "evaluated."},
        Binary{"minimum", Op::minimum, "Python's `min(left, right)`."},
        Binary{"maximum", Op::maximum, "Python's `max(left, right)`."},
        Binary{"lt", Op::lt, "`left < right`."},
        Binary{"le", Op::le, "`left <= right`."},
        Binary{"gt", Op::gt, "`left > right`."},
        Binary{"ge", Op::ge, "`left >= right`."},
        Binary{"eq", Op::eq, "`left == right`."},
        Binary{"ne", Op::ne, "`left != right`."}}) {
    const Op op = binary.op;
    module.def(
        binary.name,
        [op](py::handle left, py::handle right) {
          return make_binary(op, left, right);
        },
        py::arg("left"), py::arg("right"), binary.doc);
  }
  module.def(
      "where",
      [](py::handle condition, py::handle then, py::handle otherwise) {
        py::handle operands[3] = {condition, then, otherwise};
        return make_operation(Op::where, operands, 3);
      },
      py::arg("condition"), py::arg("then"), py::arg("otherwise"),
      "`then if condition else otherwise`: a value, not a decision. Both arms "
      "evaluate.");

  module.def(
      "nodes_built", [] { return next_serial; },
      "The nodes built in this process.");
  module.def(
      "nodes_alive", [] { return intern_table().size(); },
      "The nodes alive now.");

  py::class_<DomainMemo>(
      module, "DomainMemo",
      "The memo of one symbol domain: each node evaluated once at every T, "
      "children first, and held with its domain values for the domain's life, "
      "and each decision.")
      .def(py::init([](const std::vector<int64_t>& token_counts) {
             return new DomainMemo(token_counts);
           }),
           py::arg("token_counts"))
      .def("decide", &DomainMemo::decide)
      .def("change_witnesses", &DomainMemo::change_witnesses)
      .def("constant", &DomainMemo::constant)
      .def("value_at_index", &DomainMemo::value_at_index)
      .def("values", &DomainMemo::values)
      .def("__len__", &DomainMemo::evaluated_nodes)
      .def("__contains__", &DomainMemo::holds)
      .def_property_readonly("element_evaluations",
                             &DomainMemo::element_evaluations)
      .def_property_readonly("domain_values_bytes",
                             &DomainMemo::domain_values_bytes)
      .def_property_readonly("decide_calls", &DomainMemo::decide_calls)
      .def_property_readonly("decide_memo_hits", &DomainMemo::decide_memo_hits)
      .def_property_readonly("decided_conditions",
                             &DomainMemo::decided_conditions);
}
