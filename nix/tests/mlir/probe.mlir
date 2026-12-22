module {
  func.func @frame() -> i64 {
    %zero = arith.constant 0 : i64
    %value = imvk_probe.constant 42
    %sum = arith.addi %value, %zero : i64
    return %sum : i64
  }
}
