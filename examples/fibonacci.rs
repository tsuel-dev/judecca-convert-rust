// Rust example: structs, impl methods, enum, match, recursion, and ranges
const SCALE: u64 = 2;

enum Mode {
    Add = 0,
    Mul = 1,
}

struct Vec2 {
    x: u64,
    y: u64,
}

impl Vec2 {
    fn manhattan(&self) -> u64 {
        self.x + self.y
    }
}

fn fib(n: u64) -> u64 {
    if n <= 1 {
        return n;
    }
    fib(n - 1) + fib(n - 2)
}

fn apply_mode(mode: u64, a: u64, b: u64) -> u64 {
    match mode {
        0 => a + b,
        1 => a * b,
        _ => a,
    }
}

fn main() -> u64 {
    let p = Vec2 { x: 4, y: 6 };
    let dist = p.manhattan();
    let f7 = fib(7);
    let mut range_sum: u64 = 0;
    for step in 1..=4 {
        range_sum += step;
    }
    // dist(10) + f7(13) + apply_mode(Mul, SCALE(2), range_sum(10)) = 43
    let total = dist + f7 + apply_mode(Mode::Mul, SCALE, range_sum);
    println!("{}", total);
    total
}
