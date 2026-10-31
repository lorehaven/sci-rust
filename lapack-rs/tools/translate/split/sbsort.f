      SUBROUTINE SBSORT( N, S, U, LDU, VT, LDVT, WANTZ )
*
*     Sort S(1:N) into ascending order by straight selection, applying
*     the same permutation to the columns of U and the rows of VT when
*     WANTZ is .TRUE.
*
      LOGICAL            WANTZ
      INTEGER            N, LDU, LDVT
      REAL   S( * ), U( LDU, * ), VT( LDVT, * )
      INTEGER            I, J, K
      REAL   P
      EXTERNAL           SSWAP
      INTRINSIC          ABS
      DO 20 I = 1, N - 1
         K = I
         P = S( I )
         DO 10 J = I + 1, N
            IF( S( J ).LT.P ) THEN
               K = J
               P = S( J )
            END IF
   10    CONTINUE
         IF( K.NE.I ) THEN
            S( K ) = S( I )
            S( I ) = P
            IF( WANTZ ) THEN
               CALL SSWAP( N, U( 1, I ), 1, U( 1, K ), 1 )
               CALL SSWAP( N, VT( I, 1 ), LDVT, VT( K, 1 ), LDVT )
            END IF
         END IF
   20 CONTINUE
      RETURN
      END
