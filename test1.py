import random
import time

BOARD_SIZE = 15
EMPTY = '.'
BLACK = '●'  # 플레이어
WHITE = '○'  # 컴퓨터

def create_board():
    return [[EMPTY for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]

def print_board(board):
    header = "   " + " ".join([f"{i:2}" for i in range(BOARD_SIZE)])
    print(header)
    for i in range(BOARD_SIZE):
        row_str = "  ".join(board[i])
        print(f"{i:2}  {row_str}")
    print()

def is_valid_move(board, row, col):
    if 0 <= row < BOARD_SIZE and 0 <= col < BOARD_SIZE:
        return board[row][col] == EMPTY
    return False

def check_win(board, row, col, stone):
    directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    for dr, dc in directions:
        count = 1
        
        # 한쪽 방향
        r, c = row + dr, col + dc
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r][c] == stone:
            count += 1
            r += dr
            c += dc
            
        # 반대쪽 방향
        r, c = row - dr, col - dc
        while 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r][c] == stone:
            count += 1
            r -= dr
            c -= dc
            
        if count >= 5:
            return True
    return False

def get_computer_move(board, computer_stone):
    player_stone = BLACK if computer_stone == WHITE else WHITE
    best_score = -1
    best_moves = []
    
    # 보드가 비어있는지 확인 (첫 수일 경우 중앙에 두도록 함)
    is_empty = all(board[r][c] == EMPTY for r in range(BOARD_SIZE) for c in range(BOARD_SIZE))
    if is_empty:
        return BOARD_SIZE // 2, BOARD_SIZE // 2
        
    directions = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] != EMPTY:
                continue
                
            score = 0
            
            # 컴퓨터의 이득(공격)과 플레이어의 방해(수비)를 모두 평가
            for stone in (computer_stone, player_stone):
                for dr, dc in directions:
                    count = 1
                    open_ends = 0
                    
                    # 한쪽 끝 확인
                    nr, nc = r + dr, c + dc
                    while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr][nc] == stone:
                        count += 1
                        nr += dr
                        nc += dc
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr][nc] == EMPTY:
                        open_ends += 1
                        
                    # 반대쪽 끝 확인
                    nr, nc = r - dr, c - dc
                    while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr][nc] == stone:
                        count += 1
                        nr -= dr
                        nc -= dc
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and board[nr][nc] == EMPTY:
                        open_ends += 1
                        
                    # 수비를 조금 더 중요하게 생각하도록 가중치 설정
                    weight = 1.0 if stone == computer_stone else 1.2
                    
                    if count >= 5:
                        score += 100000 * weight  # 승리 혹은 패배 직전
                    elif count == 4 and open_ends >= 1:
                        score += 10000 * weight   # 열린 4목 (무조건 막거나 두어야 함)
                    elif count == 3 and open_ends == 2:
                        score += 1000 * weight    # 열린 3목
                    elif count == 3 and open_ends == 1:
                        score += 100 * weight     # 닫힌 3목
                    elif count == 2 and open_ends == 2:
                        score += 10 * weight      # 열린 2목
                    elif count == 2 and open_ends == 1:
                        score += 1 * weight       # 닫힌 2목
            
            # 초반에는 중앙에 가깝게 두도록 추가 점수 부여
            center_dist = abs(r - BOARD_SIZE // 2) + abs(c - BOARD_SIZE // 2)
            score += (30 - center_dist) * 0.1
            
            if score > best_score:
                best_score = score
                best_moves = [(r, c)]
            elif score == best_score:
                best_moves.append((r, c))
                
    if best_moves:
        return random.choice(best_moves)
    else:
        return -1, -1

def play_omok_vs_computer():
    board = create_board()
    
    print("=" * 40)
    print("      파이썬 오목 게임 (vs 컴퓨터)")
    print("=" * 40)
    print(f"당신(플레이어)은 흑돌({BLACK})을 사용합니다.")
    print(f"컴퓨터는 백돌({WHITE})을 사용합니다.")
    print("좌표 입력 예시: '7 7' (행 열을 띄어쓰기로 구분)")
    print("=" * 40)
    print()
    
    while True:
        print_board(board)
        
        # 플레이어 턴
        try:
            move = input(f"당신의 차례입니다({BLACK}). 위치를 입력하세요 (행 열): ")
            if move.lower() in ('q', 'quit', 'exit', '종료'):
                print("게임을 종료합니다.")
                break
            
            row, col = map(int, move.split())
        except ValueError:
            print("\n[오류] 잘못된 입력입니다. 두 개의 숫자를 띄어쓰기로 구분하여 입력해주세요. (예: 7 7)\n")
            continue
            
        if not is_valid_move(board, row, col):
            print("\n[오류] 사용할 수 없는 위치입니다. 빈 칸의 올바른 좌표를 입력해주세요.\n")
            continue
            
        board[row][col] = BLACK
        
        if check_win(board, row, col, BLACK):
            print_board(board)
            print("🎉 축하합니다! 당신이 승리했습니다! 🎉")
            break
            
        # 보드가 가득 찼는지(무승부) 확인
        if all(board[r][c] != EMPTY for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)):
            print_board(board)
            print("더 이상 둘 곳이 없습니다. 무승부입니다!")
            break
            
        # 컴퓨터 턴
        print("\n컴퓨터가 생각 중입니다...\n")
        time.sleep(1)  # 사람이 두는 것처럼 약간의 딜레이
        
        comp_row, comp_col = get_computer_move(board, WHITE)
        if comp_row == -1:
            print("더 이상 둘 곳이 없습니다. 무승부입니다!")
            break
            
        board[comp_row][comp_col] = WHITE
        print(f"컴퓨터가 ({comp_row}, {comp_col}) 위치에 두었습니다.\n")
        
        if check_win(board, comp_row, comp_col, WHITE):
            print_board(board)
            print("💻 컴퓨터가 승리했습니다. 다음 기회에 도전해보세요!")
            break

if __name__ == "__main__":
    play_omok_vs_computer()
